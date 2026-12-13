"""Обучение Panda PickCube с RSL-RL (PPO).

Запуск:
    python3 train.py
    python3 train.py --num_envs 4096 --max_iters 1001
    python3 train.py --exp_name my_run --resume logs/my_run/model_150.pt
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_num_envs,
    default_torch_device,
    rslrl_brax_wrapper_jax_device_rank,
)

import jax
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import ENV_NAME, build_runner_cfg


jax.config.update("jax_default_matmul_precision", "highest")


def checkpoints(directory):
    return sorted(
        (path for path in Path(directory).glob("model_*.pt") if path.stem[6:].isdigit()),
        key=lambda path: int(path.stem[6:]),
    )


class CheckpointRunner(OnPolicyRunner):
    def save(self, path, infos=None):
        self.logger.writer.flush()
        checkpoint = self.alg.save()
        checkpoint["iter"] = self.current_learning_iteration
        checkpoint["infos"] = {
            **(infos or {}),
            "training_seconds": self.prior_training_seconds + time.monotonic() - self.started_at,
        }
        target = Path(path)
        with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
        try:
            torch.save(checkpoint, temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        self.logger.save_model(path, self.current_learning_iteration)
        if self.keep_checkpoints:
            for older in checkpoints(target.parent)[:-self.keep_checkpoints]:
                older.unlink(missing_ok=True)
        print(f"Чекпоинт: {target.name}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение PandaPickCube (RSL-RL PPO)")
    parser.add_argument("--exp_name", type=str, default=None,
                        help="Имя эксперимента (default: PandaPickCube_YYYYMMDD_HHMMSS)")
    parser.add_argument("--num_envs", type=int, default=None,
                        help="Число параллельных сред (по умолчанию: 4096 на CUDA, меньше на CPU/MPS)")
    parser.add_argument("--max_iters", type=int, default=1001,
                        help="Итоговое число итераций обучения, включая предыдущие сеансы")
    parser.add_argument("--iterations-per-run", type=int,
                        help="Число итераций за один запуск")
    parser.add_argument("--keep-checkpoints", type=int,
                        help="Число последних контрольных точек, которые нужно хранить")
    parser.add_argument("--device", type=str, default=None,
                        help="Устройство PyTorch (по умолчанию: лучший доступный cuda/mps/cpu)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Путь к чекпоинту для продолжения обучения")
    parser.add_argument("--save_interval", type=int, default=50,
                        help="Интервал сохранения чекпоинтов (default: 50)")
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed (default: 1)")
    parser.add_argument("--reward-component",
                        choices=("gripper_box", "box_target", "robot_target_qpos"),
                        help="Компонента награды для единичного изменения")
    parser.add_argument("--reward-weight", type=float,
                        help="Новое значение веса выбранной компоненты")
    args = parser.parse_args()
    if (args.reward_component is None) != (args.reward_weight is None):
        parser.error("--reward-component и --reward-weight нужно задавать вместе")
    for option in ("max_iters", "iterations_per_run", "keep_checkpoints", "save_interval"):
        value = getattr(args, option)
        if value is not None and value < 1:
            parser.error(f"{option}: нужно положительное целое число")
    return args


def resolve_log_dir(args) -> str:
    """Возвращает директорию лога и создаёт её."""
    if args.exp_name:
        exp_name = args.exp_name
    elif args.resume:
        # Продолжаем тот же эксперимент: берём имя из пути к чекпоинту
        exp_name = os.path.basename(os.path.dirname(os.path.abspath(args.resume)))
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"{ENV_NAME}_{timestamp}"

    log_dir = os.path.join("logs", exp_name)
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    device = default_torch_device(args.device)
    num_envs = default_num_envs(args.num_envs)
    device_rank = rslrl_brax_wrapper_jax_device_rank(device)

    log_dir = resolve_log_dir(args)

    print(f"Среда:            {ENV_NAME}")
    print(f"Устройство:       {device}")
    print(f"Параллельных сред: {num_envs}")
    print(f"Итерации:         {args.max_iters}")
    print(f"Лог/чекпоинты:    {log_dir}")
    print()

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    if args.reward_component is not None:
        env_cfg.reward_config.scales[args.reward_component] = args.reward_weight
    raw_env = registry.load(ENV_NAME, config=env_cfg)

    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=num_envs,
        seed=args.seed,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=device_rank,
    )
    brax_env.device = torch.device(device)
    # RSL-RL 3.x Logger обращается к env.cfg, которого нет в RSLRLBraxWrapper
    brax_env.cfg = {}

    cfg_dict = build_runner_cfg(raw_env.observation_size)
    cfg_dict["seed"] = args.seed
    cfg_dict["max_iterations"] = args.max_iters
    cfg_dict["save_interval"] = args.save_interval

    # Сохраняем конфиг до создания runner'а (construct_algorithm делает pop на actor/critic)
    config_path = Path(log_dir) / "config.json"
    settings = {"seed": args.seed, "num_envs": num_envs, "max_iters": args.max_iters,
                "reward_component": args.reward_component, "reward_weight": args.reward_weight}
    if config_path.is_file():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous.get("run_settings", settings) != settings:
            raise ValueError(f"Настройки эксперимента изменились: {config_path}")
    else:
        temporary = config_path.with_suffix(".tmp")
        temporary.write_text(json.dumps({**cfg_dict, "run_settings": settings}, indent=2, default=str),
                             encoding="utf-8")
        temporary.replace(config_path)
    print(f"Конфиг сохранён: {config_path}")

    runner = CheckpointRunner(brax_env, cfg_dict, log_dir, device=device)
    runner.logger.git_status_repos[:] = [__file__]
    runner.prior_training_seconds = 0.0
    runner.keep_checkpoints = args.keep_checkpoints

    if args.resume:
        print(f"Загрузка чекпоинта: {args.resume}")
        infos = runner.load(args.resume, map_location=device) or {}
        runner.prior_training_seconds = infos.get("training_seconds", 0.0)
        runner.current_learning_iteration += 1
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]

    remaining = args.max_iters - runner.current_learning_iteration
    if remaining <= 0:
        return
    iterations = min(remaining, args.iterations_per_run or remaining)
    # Оставляем последнему сеансу достаточно шагов, чтобы закончить хотя бы один эпизод.
    episode_iterations = -(-env_cfg.episode_length // cfg_dict["num_steps_per_env"])
    if remaining - iterations < episode_iterations:
        iterations = remaining

    print("=" * 60)
    print("  Начинаю обучение...")
    print("=" * 60)
    print()

    runner.started_at = time.monotonic()
    runner.learn(
        num_learning_iterations=iterations,
        init_at_random_ep_len=False,
    )
    elapsed = time.monotonic() - runner.started_at

    print()
    print("=" * 60)
    print(f"  Обучение завершено за {elapsed:.0f} с ({elapsed / 60:.1f} мин)")
    print(f"  Логи и чекпоинты: {log_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
