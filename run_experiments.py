"""Запуск опытов по плану практики и сохранение измерений в CSV."""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


EXPERIMENTS = {
    "baseline": (1001, []),
    "max_iters_500": (500, []),
    "box_target_strong": (1001, ["--reward-component", "box_target", "--reward-weight", "40.0"]),
    "qpos_strong": (1001, ["--reward-component", "robot_target_qpos", "--reward-weight", "30.0"]),
    "gripper_box_zero": (1001, ["--reward-component", "gripper_box", "--reward-weight", "0.0"]),
}


def run(script, arguments, log_path, output_dir, append=False):
    source = Path(__file__).with_name(script).resolve()
    command = [sys.executable, "-u", str(source), *arguments]
    with log_path.open("a" if append else "w", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace",
                              cwd=output_dir) as process:
            for line in process.stdout:
                log.write(line)
                iteration = re.search(r"Learning iteration (\d+)/(\d+)", line)
                if iteration and int(iteration[1]) % 50 == 0:
                    print(f"Итерация {iteration[1]} из {iteration[2]}", flush=True)
                if any(marker in line for marker in ("Эпизод ", "success rate =", "Чекпоинт:")):
                    print(line.strip(), flush=True)
            if process.wait():
                log.flush()
                raise RuntimeError(f"Ошибка в {script}. Подробности: {log_path}\n"
                                   + log_path.read_text(encoding="utf-8")[-3500:])
    return log_path.read_text(encoding="utf-8")


def reward_curve(log_dir, output, final_step):
    rewards = {}
    for path in log_dir.glob("events.out.tfevents.*"):
        events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
        for tag in events.Tags()["scalars"]:
            if tag.lower() != "train/mean_reward":
                continue
            for event in events.Scalars(tag):
                if event.step <= final_step and (event.step not in rewards or
                                                  event.wall_time >= rewards[event.step].wall_time):
                    rewards[event.step] = event
    if final_step not in rewards:
        raise ValueError(f"В {log_dir} нет финального значения Train/mean_reward за шаг {final_step}")
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("iteration", "mean_reward"))
        writer.writerows((step, rewards[step].value) for step in sorted(rewards))
    return rewards[final_step].value


def latest_checkpoint(log_dir):
    return max(
        ((int(path.stem[6:]), path) for path in log_dir.glob("model_*.pt") if path.stem[6:].isdigit()),
        default=(-1, None),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, help="Одинаковое число сред для всех опытов")
    parser.add_argument("--exp", choices=EXPERIMENTS, action="append",
                        help="Имя отдельного опыта. Без флага запускается весь план")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(),
                        help="Каталог для чекпоинтов, логов и результатов")
    parser.add_argument("--iterations-per-run", type=int,
                        help="Примерный предел итераций за один запуск выбранного опыта")
    args = parser.parse_args()
    names = args.exp or list(EXPERIMENTS)
    if args.iterations_per_run is not None and (args.iterations_per_run < 4 or len(names) != 1):
        parser.error("Запуск по частям требует один --exp и хотя бы 4 итерации")

    output_dir = args.output_dir.resolve()
    results = output_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    shared = ["--seed", "1"]
    if args.num_envs is not None:
        shared.extend(("--num_envs", str(args.num_envs)))
    for name in names:
        summary_path = results / f"{name}_summary.csv"
        if summary_path.is_file():
            print(f"{name}: результаты уже сохранены в {summary_path}", flush=True)
            continue
        max_iters, variant = EXPERIMENTS[name]
        log_dir = output_dir / "logs" / name
        step, checkpoint = latest_checkpoint(log_dir)
        if step + 1 < max_iters:
            print(f"{name}: сохранено {step + 1} из {max_iters} итераций", flush=True)
            train_args = ["--exp_name", name, "--max_iters", str(max_iters),
                          "--save_interval", "10", "--keep-checkpoints", "3", *shared, *variant]
            if checkpoint is not None:
                train_args.extend(("--resume", str(checkpoint)))
            if args.iterations_per_run is not None:
                train_args.extend(("--iterations-per-run", str(args.iterations_per_run)))
            run("train.py", train_args, results / f"{name}_train.log", output_dir, append=True)
            step, checkpoint = latest_checkpoint(log_dir)
            print(f"{name}: сохранено {step + 1} из {max_iters} итераций", flush=True)
        if step + 1 < max_iters:
            continue
        if step + 1 != max_iters:
            raise ValueError(f"Чекпоинт {checkpoint} выходит за план из {max_iters} итераций")
        reward = reward_curve(log_dir, results / f"{name}_reward.csv", step)
        print(f"Инференс: {name}, {checkpoint.name}", flush=True)
        summary = run("inference.py", ["--checkpoint", str(checkpoint), "--episodes", "10",
                                        "--seed", "42", "--headless"],
                      results / f"{name}_inference.log", output_dir)
        counts = re.search(r"захватов (\d+)/10, success rate = (\d+)/10", summary)
        if counts is None:
            raise ValueError(f"Не удалось извлечь результаты 10 эпизодов: {name}")
        import torch

        metadata = torch.load(checkpoint, weights_only=True, map_location="cpu").get("infos") or {}
        elapsed = metadata.get("training_seconds")
        temporary = summary_path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("experiment", "checkpoint", "mean_reward", "successes",
                             "grasps", "episodes", "training_seconds"))
            writer.writerow((name, checkpoint.name, reward, counts[2], counts[1], 10,
                             round(elapsed) if elapsed is not None else ""))
        temporary.replace(summary_path)


if __name__ == "__main__":
    main()
