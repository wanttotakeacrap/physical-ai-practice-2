"""Запуск опытов по плану практики и сохранение измерений в CSV."""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


EXPERIMENTS = {
    "baseline": [],
    "max_iters_500": ["--max_iters", "500"],
    "box_target_strong": ["--reward-component", "box_target", "--reward-weight", "40.0"],
    "qpos_strong": ["--reward-component", "robot_target_qpos", "--reward-weight", "30.0"],
    "gripper_box_zero": ["--reward-component", "gripper_box", "--reward-weight", "0.0"],
}


def run(script, arguments, log_path):
    command = [sys.executable, "-u", script, *arguments]
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as process:
            for line in process.stdout:
                log.write(line)
                iteration = re.search(r"Learning iteration (\d+)/(\d+)", line)
                if iteration and int(iteration[1]) % 50 == 0:
                    print(f"Итерация {iteration[1]} из {iteration[2]}", flush=True)
                if "Эпизод " in line or "success rate =" in line:
                    print(line.strip(), flush=True)
            if process.wait():
                log.flush()
                raise RuntimeError(f"Ошибка в {script}. Подробности: {log_path}\n"
                                   + log_path.read_text(encoding="utf-8")[-3500:])
    return log_path.read_text(encoding="utf-8")


def reward_curve(log_dir, output):
    events = EventAccumulator(str(log_dir), size_guidance={"scalars": 0}).Reload()
    tags = events.Tags()["scalars"]
    tag = next((name for name in tags if name.lower() == "train/mean_reward"), None)
    if tag is None:
        raise ValueError(f"В журнале TensorBoard отсутствует Train/mean_reward: {tags}")
    rewards = events.Scalars(tag)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("iteration", "mean_reward"))
        writer.writerows((event.step, event.value) for event in rewards)
    return rewards[-1].value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, help="Одинаковое число сред для всех опытов")
    parser.add_argument("--exp", choices=EXPERIMENTS, action="append",
                        help="Имя отдельного опыта. Без флага запускается весь план")
    args = parser.parse_args()
    names = args.exp or list(EXPERIMENTS)
    root = Path("logs")
    for name in names:
        log_dir = root / name
        if log_dir.exists():
            parser.error(f"Каталог {log_dir} уже существует. Сохраните его отдельно перед повтором.")

    results = Path("results")
    results.mkdir(exist_ok=True)
    shared = ["--seed", "1"]
    if args.num_envs is not None:
        shared.extend(("--num_envs", str(args.num_envs)))
    for name in names:
        print(f"Обучение: {name}", flush=True)
        log_dir = root / name
        train_args = ["--exp_name", name, *shared, *EXPERIMENTS[name]]
        train_log = run("train.py", train_args, results / f"{name}_train.log")
        checkpoint = max(log_dir.glob("model_*.pt"), key=lambda path: int(path.stem[6:]))
        reward = reward_curve(log_dir, results / f"{name}_reward.csv")
        elapsed = re.search(r"Обучение завершено за (\d+) с", train_log)
        print(f"Инференс: {name}, {checkpoint.name}", flush=True)
        summary = run("inference.py", ["--checkpoint", str(checkpoint), "--episodes", "10",
                                        "--seed", "42", "--headless"],
                      results / f"{name}_inference.log")
        counts = re.search(r"захватов (\d+)/10, success rate = (\d+)/10", summary)
        if elapsed is None or counts is None:
            raise ValueError(f"Не удалось извлечь время или результаты 10 эпизодов: {name}")
        with (results / f"{name}_summary.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("experiment", "checkpoint", "mean_reward", "successes",
                             "grasps", "episodes", "training_seconds"))
            writer.writerow((name, checkpoint.name, reward, counts[2], counts[1], 10, elapsed[1]))


if __name__ == "__main__":
    main()
