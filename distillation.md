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

Команды ниже выполняйте из корня клонированного репозитория на Ubuntu 22.04 с
NVIDIA-драйвером. Они устанавливают Conda, Python, PyTorch и Genie, скачивают
teacher и создают стартовый тренировочный набор из PDB, уже включённых в репозиторий:

```bash
curl -fL -o /tmp/Miniforge3-Linux-x86_64.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash /tmp/Miniforge3-Linux-x86_64.sh -b -p "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda create -n genie3 python=3.10 pip -y
conda activate genie3
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
```

Скачайте pretrained teacher, подготовьте быстрый тренировочный набор и проверьте
GPU:

```bash
python -m pip install --upgrade huggingface_hub
sed -i 's/\r$//' scripts/setup/download.sh
bash scripts/setup/download.sh --weights
python scripts/setup/prepare_quickstart_data.py --limit 16
python -c "import torch, genie3; print('torch', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

Убедитесь, что teacher и данные на месте:

```bash
test -f pretrained/v1/checkpoints/step=600000.ckpt && echo "teacher found"
test -f data/train/quickstart/info.csv && echo "training data found"
```

`cuda available` должен быть `True`. Файл [configs/distillation_genie.yaml](configs/distillation_genie.yaml)
уже настроен на `data/train/quickstart`, а [distillation.yaml](distillation.yaml)
ссылается на teacher. Команда `--limit 16` использует 16 PDB-файлов из уже
включённых в репозиторий бенчмарков; `steps: 10` и `L_max: 4` в конфиге нужны
для короткого запуска. Это проверяет полный путь и создаёт student checkpoint,
но не является полноценным обучением для научного сравнения.

Для большого запуска укажите в `configs/distillation_genie.yaml` каталог с
полным AFDB набором в формате Genie: `info.csv` и соответствующие ему
`pdbs/<name>.pdb.gz`; затем увеличьте `steps` и `L_max` в `distillation.yaml`.
`scripts/setup/download.sh --data` скачивает манифесты `info.csv`, но не сами
1.18 млн PDB-файлов, поэтому одного этого скачивания для полного AFDB обучения
недостаточно.

Для бенчмарков установите дополнительные fold-модели и системные инструменты
Genie тем же Conda-окружением. Установщик ниже делает полную установку ESMFold,
ColabFold и других утилит; перед запуском уберите CRLF у shell-скрипта:

```bash
sed -i 's/\r$//' scripts/setup/setup.sh
bash scripts/setup/setup.sh
conda activate genie3
```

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
