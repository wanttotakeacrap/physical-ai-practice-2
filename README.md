# Практика 2 — эксперименты с обучением PandaPickCube

Цель работы — измерить, как масштаб обучения и веса компонентов награды влияют на политику PPO. Исходный код среды запуска взят из [учебного шаблона](https://github.com/novikov-denis/ap-physicalai-1/tree/70ea0fe).

## Самостоятельный эксперимент

**Вопрос.** Как изменится качество захвата и переноса куба, если убрать награду за приближение захвата к кубу?

**Гипотеза до запуска.** При изменении `env_cfg.reward_config.scales.gripper_box` с `4.0` на `0.0` итоговые `mean_reward` и SR снизятся относительно baseline. Значение `mean_reward` может снизиться уже из-за исключения положительного слагаемого. Ожидаю также снижения SR, поскольку успешному переносу обычно предшествует приближение захвата к кубу, а без промежуточного поощрения агенту труднее обнаружить эту последовательность действий.

**Проверка.** Отдельно сравниваю итоговую награду обучения и число успешных эпизодов из десяти. Для проверки использую одинаковые начальные условия (`--seed 42` в `inference.py`) и один порог успеха. Эпизод успешен, если в конце расстояние между кубом и целью меньше 0,05 м.

## Конфигурации

| Эксперимент | Изменение в конфигурации |
| --- | --- |
| `baseline` | Исходная конфигурация |
| `max_iters_500` | `max_iters = 500` |
| `box_target_strong` | `env_cfg.reward_config.scales.box_target = 40.0` |
| `qpos_strong` | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` |
| `gripper_box_zero` | `env_cfg.reward_config.scales.gripper_box = 0.0` |

Во всех запусках используется `--seed 1` для обучения. Для каждой модификации начальная точка — исходная конфигурация.

## Воспроизведение

Откройте `PandaPickCube-Practice-2.ipynb` в Google Colab и выберите среду GPU T4. Ноутбук устанавливает зависимости, загружает модель робота, последовательно запускает пять опытов и сохраняет измерения в `results/`.

На машине с Linux, Python 3.12 и NVIDIA CUDA 12 те же запуски можно выполнить из терминала. Установите зависимости в виртуальном окружении командой `python3 -m pip install -r requirements.txt`.

```bash
python3 train.py --exp_name baseline
python3 train.py --exp_name max_iters_500 --max_iters 500
python3 train.py --exp_name box_target_strong --reward-component box_target --reward-weight 40.0
python3 train.py --exp_name qpos_strong --reward-component robot_target_qpos --reward-weight 30.0
python3 train.py --exp_name gripper_box_zero --reward-component gripper_box --reward-weight 0.0
```

Для каждого запуска возьмите чекпоинт с наибольшим номером из `logs/<эксперимент>/` и измерьте SR. Например, для контрольного запуска:

```bash
python3 inference.py --checkpoint logs/baseline/model_1000.pt --episodes 10 --seed 42 --headless
```

Финальную `mean_reward` берём из лога **обучения**. Итоговое число успехов, число захватов и расстояния до цели — из лога **инференса**. При изменении весов награды её абсолютный масштаб тоже меняется, поэтому сравнение качества политики опирается на SR и наблюдаемое поведение.
