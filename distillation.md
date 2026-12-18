# Дистилляция Genie с параллельными головами

В репозитории Genie backbone — DDPM-денойзер, предсказывающий структуру. Student
сохраняет его, берёт внутреннее представление transformer и добавляет `N`
линейных голов `c_s → 3`. Выход каждой головы трактуется как локальная скорость;
noisy-frame Genie переводит её в глобальные координаты. У teacher нет velocity
head, поэтому целевая скорость вычисляется как смещение между соседними
состояниями штатного детерминированного DDIM, делённое на `Δt`. Student учится
предсказывать эту скорость. На генерации соседние головы усредняются, затем
выполняется Euler-переход `X ← X + Δt · v`. Student сохраняется до fuse;
объединение выполняется только в памяти во время оценки.

## 1. Окружение и исходные данные

Команды ниже выполняйте из корня репозитория в Linux или WSL. Нужны установленный
Conda/Mamba, Git и NVIDIA-драйвер с CUDA-совместимой GPU. Установщик Genie создаёт
окружение `genie3`, ставит пакет и зависимости генерации и оценки:

```bash
bash scripts/setup/setup.sh
conda activate genie3
```

Скачайте опубликованные Genie веса и тренировочные данные:

```bash
bash scripts/setup/download.sh
```

Если teacher и данные уже подготовлены, можно скачать их отдельно:

```bash
bash scripts/setup/download.sh --weights
bash scripts/setup/download.sh --data
```

Проверьте, что пакет импортируется и PyTorch видит GPU:

```bash
python -c "import torch, genie3; print('torch', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

`cuda available` должен быть `True` для обучения на GPU. Установщик также
ставит инструменты, нужные примерам оценки с ESMFold и ColabFold. Для обучения
нужны Genie training YAML, teacher-чекпойнт и тренировочные данные; для
бенчмарков дополнительно нужны датасеты из соответствующих `examples/` и
настроенная оценочная модель.

Подготовьте обычный тренировочный YAML Genie, такой как используется командой
`genie3 train`. В нём должны быть заданы `io.project`, `name`, `data`,
`model.name` и `diffusion.name`; раздел `data` указывает генераторы обучающих
примеров и необходимые Genie feature pipelines. Подготовьте модель и teacher
чекпойнт, совместимые с этой конфигурацией. Скрипт использует именно эту
конфигурацию для архитектуры модели и `GenieDataModule`.

## 2. Настройка и запуск обучения

Отредактируйте [distillation.yaml](distillation.yaml):

- `genie_config` — путь к тренировочной конфигурации Genie.
- `teacher_checkpoint` — Lightning-чекпойнт teacher Genie.
- `N` — число голов; оно должно совпадать с `diffusion.diffusion.n_timestep`
  teacher.
- `L_min` и `L_max` — минимальная и максимальная длины сегмента траектории.
  Требуется `N % L_min == 0` и `1 <= L_min <= L_max <= N`.
- `BATCH_SIZE` — размер обучающего батча на один генератор данных.
- `LR`, `steps`, `device`, `output_dir`, `save_every` и `log_every` управляют
  оптимизацией, устройством и сохранением результатов.

Запустите из корня репозитория:

```bash
python scripts/train_distillation.py --config distillation.yaml
```

В каждом шаге обучения выбирается момент шума из равномерной сетки, student
Euler-интегрирует участок траектории без градиента, затем скорости teacher и
соответствующей головы student сравниваются на достигнутом состоянии. Градиенты
обновляют student; teacher остаётся замороженным. Промежуточные
чекпойнты и финальный `student.pt` записываются в `output_dir`. В `student.pt`
сохраняются все головы до слияния, значение `N` и метаданные teacher.

## 3. Генерация и сравнение на бенчмарках

Используйте штатный YAML эксперимента Genie, содержащий секции `experiment`,
`paths`, `generation` и `evaluation`. Такие конфигурации уже есть в
`examples/unconditional/experiment.yaml`,
`examples/motif_scaffolding/experiment.yaml` и
`examples/binder_design/experiment.yaml`. Убедитесь, что пути к датасету,
папке с проблемами и внешним fold-моделям настроены для вашей машины. Передайте
каждый YAML отдельно; генерация и Genie evaluation выполняются для этой
конфигурации автоматически. В `generation.base.config` должна быть указана та
же конфигурация архитектуры Genie, что использовалась при обучении student.

Пример для unconditional benchmark:

```bash
python scripts/evaluate_distillation.py \
  --config examples/unconditional/experiment.yaml \
  --checkpoint runs/distillation/student.pt \
  --nfe 100 --devices 1
```

Повторите с конфигурациями motif scaffolding и binder design:

```bash
python scripts/evaluate_distillation.py --config examples/motif_scaffolding/experiment.yaml --checkpoint runs/distillation/student.pt --nfe 100 --devices 1
python scripts/evaluate_distillation.py --config examples/binder_design/experiment.yaml --checkpoint runs/distillation/student.pt --nfe 100 --devices 1
```

Параметр `--nfe` обязателен. Он должен быть целым делителем `N`; например,
для `N=1000` доступны 100, 50, 20 или 10 шагов. При оценке скрипт делает
Euler-переходы и равномерно усредняет velocity-головы в каждой группе. Выходы
сохраняются в отдельную папку с суффиксом
`-student-nfe<NFE>`, чтобы результаты разных NFE не перезаписывали друг друга.
Затем запускаются метрики Genie из секции `evaluation` (включая настроенную
модель фолдинга и метрики конкретного бенчмарка).

Для сравнения с teacher выполните обычную команду Genie на копии того же YAML
эксперимента, указав teacher-чекпойнт в `generation.base.checkpoint`.
Параметры датасета, число образцов, seed и секцию `evaluation` оставьте такими
же. Отдельные выходные директории teacher и student позволяют напрямую
сравнить созданные Genie evaluation отчёты и CSV. Чтобы сравнить несколько
скоростей student, запустите команду ещё раз с разным `--nfe`; чекпойнт student
при этом не меняется.

## Ограничения реализации

Teacher target velocity определяется секущей штатного DDIM-перехода, так как
сам Genie не задаёт непрерывное flow velocity. Student интегрирует эти скорости
явным методом Эйлера по равномерной сетке. NFE должен делить N, чтобы fused
группы имели одинаковое целое число голов. Внешние бенчмарк-данные, GPU и
fold-модели необходимо подготовить отдельно в соответствии с README Genie.
