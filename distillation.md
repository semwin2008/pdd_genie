# Дистилляция Genie 3: запуск с чистого сервера

## Модели и время

Genie 3 обучен как DDPM и при генерации использует DDIM sampler. Время `u`
здесь направлено от шума (`u=0`) к структуре (`u=1`). Flow teacher получается
из тех же обученных весов заменой переменных: прогноз шума Genie вместе с
cosine-расписанием задаёт детерминированный переход DDIM. Скорость вычисляется
как конечная разность этого перехода на тонкой сетке `N`. Отдельно обучать
teacher не требуется. Исходный Genie и flow teacher имеют одни веса, но
разные способы интегрирования.

В исходной Genie нет отдельной линейной головы скорости: `StructureNet`
нелинеен. Backbone teacher поэтому содержит всю сеть Genie. После
преобразования выхода в скорость добавлена тождественная линейная голова
`3 → 3`. Student получает копию backbone и `L_max` копий этой головы.

При дистилляции выбираются стартовый индекс `n`, кратный `L_min`, и голова
`k` из диапазона `0..L_max-1`. Student один раз вычисляет все скорости;
первые `k` ведут состояние методом Эйлера до `n+k`. Teacher интегрируется
оттуда на следующем интервале. Голова `k` получает masked MSE по средней
скорости teacher. Градиент через предыдущие шаги и teacher не идёт.

При инференсе равномерные интервалы позволяют усреднить веса первых
`L=N/NFE` голов. Ровно `NFE` шагов требуют по одному проходу backbone и
одной fused-головы. При `predict_sequence: true` в конце выполняется ещё
один обычный проход Genie для декодирования последовательности.

## Подготовка чистого Linux-сервера

Нужны NVIDIA GPU с CUDA-драйвером, доступ к GitHub, Hugging Face и AlphaFold
DB, а также достаточно места для весов и данных. На чистой Ubuntu от root:

```bash
apt-get update && apt-get install -y git curl wget
curl -fL -o /root/Miniforge3.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash /root/Miniforge3.sh -b -p /root/miniforge3
export PATH=/root/miniforge3/bin:$PATH
git clone --branch relative https://github.com/semwin2008/pdd_genie.git
cd pdd_genie
bash scripts/setup/setup.sh
conda activate genie3
bash scripts/setup/download.sh --weights
bash scripts/setup/download.sh --data
```

`setup.sh` устанавливает Genie и инструменты оценки: ESMFold, ColabFold,
ProteinMPNN и другие. `download.sh --weights` кладёт конфиг и checkpoint
Genie в `pretrained/v1/`. Опция `--data` скачивает только CSV-манифесты:
тренировочные PDB не включены.

На ARM64/GB10 штатный `setup.sh` не подходит: он устанавливает
`gcc_linux-64` и закреплённый в `setup.py` PyTorch 2.7.1. Для чистого
ARM64-сервера используйте отдельное окружение Python 3.12 и CUDA 13:

```bash
apt-get update && apt-get install -y git curl wget g++ dssp
curl -fL -o /root/Miniforge3.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash /root/Miniforge3.sh -b -p /root/miniforge3
/root/miniforge3/bin/conda create -p /root/genie-arm python=3.12 pip -y
export PATH=/root/genie-arm/bin:/root/miniforge3/bin:$PATH
git clone --branch relative https://github.com/semwin2008/pdd_genie.git
cd pdd_genie
python -m pip install 'torch==2.14.1+cu130' --extra-index-url https://download.pytorch.org/whl/cu130
python -m pip install 'numpy>=2.0.2,<3' scipy pandas lightning 'biopython<1.86' ml-collections zstandard huggingface_hub pyyaml tqdm wandb tensorboard
python -m pip install --no-deps --no-build-isolation -e .
bash scripts/setup/download.sh --weights
bash scripts/setup/download.sh --data
```

Для оценки на ARM64 добавьте ESMFold и утилиты. OpenFold нужно собрать с
`-std=c++20` против PyTorch 2.14.1:

```bash
python -m pip install omegaconf dm-tree modelcif
python -m pip install git+https://github.com/NVIDIA/dllogger.git
git clone --depth 1 https://github.com/sokrypton/openfold.git /tmp/pdd-openfold
sed -i 's/c++17/c++20/g' /tmp/pdd-openfold/setup.py
python -m pip install --no-deps --no-build-isolation /tmp/pdd-openfold
python -m pip install git+https://github.com/sokrypton/esm.git deepspeed 'colabfold[alphafold]' 'jax[cuda13]' openmm
mkdir -p packages
git clone --depth 1 https://github.com/dauparas/ProteinMPNN.git packages/ProteinMPNN
git clone --depth 1 https://github.com/DunbrackLab/IPSAE.git packages/IPSAE
mkdir -p packages/dssp-2.3.0
ln -s /usr/bin/mkdssp packages/dssp-2.3.0/mkdssp
conda create -p /root/genie-eval-tools -c conda-forge -c bioconda foldseek kalign2=2.04 hhsuite=3.3.0 mmseqs2=18.8cc5c openmm -y
export PATH=/root/genie-eval-tools/bin:$PATH
python -c "from colabfold.download import download_alphafold_params; download_alphafold_params('alphafold2_multimer_v3')"
```

`TMscore` и `TMalign` также нужны оценке; их исходники и команды сборки
находятся в `scripts/setup/setup.sh`. На сервере GB10 проверена
одношаговая дистилляция и генерация с оценкой через ESMFold.
Для ColabFold с JAX 0.12 используется `--compile-mode full`, поскольку
режим `tuned` вызывает удалённую в JAX опцию XLA.

Для проверочного обучения создайте отдельный набор из 100 структур
*E. coli* AlphaFold DB длиной до 128 остатков:

```bash
python scripts/distillation/prepare_afdb.py --count 100 --max-length 128
```

Для более широкого запуска на чистом сервере можно сразу подготовить
300 структур:

```bash
python scripts/distillation/prepare_afdb.py --count 300 --max-length 128 --archive-prefix-mb 384
```

На проверенном GB10-сервере 1000 шагов запускаются именно на 300 структурах.

Скрипт читает первые 128 МБ официального архива протеома *E. coli* через
FTP AlphaFold DB, отбирает структуры по длине и pLDDT и сохраняет в
`data/train/pdd_afdb/`. Если при других параметрах структур не хватит,
передайте `--archive-prefix-mb 0` для скачивания полного архива.
Структуры задач бенчмарков в этот
набор не входят. Все относительные пути ниже считаются от корня репозитория.

## Обучение student

`distillation.yaml` задаёт `N`, `L_min`, `L_max`, `NFE`, число шагов
обучения и `teacher_substeps`. Требуется `N % L_min == 0`, `N % NFE == 0`,
`N/NFE <= L_max <= N`. По умолчанию `N=100`, `L_max=10`, `NFE=10`.
`training.afdb_datadir` указывает подготовленные PDB, а конфигурация
признаков и задач берётся из `pretrained/v1/config.yaml` Genie.
Для проверочного прогона на GB10 выбраны `teacher_substeps: 1` и
`precision: tf32`; это один шаг Эйлера teacher на интервал student.
`training.batch_size: auto` выбирает число структур по свободной памяти GPU:
примерно одна структура на 16 ГиБ, максимум восемь. Значение можно задать
числом вручную, если длина структур или другие процессы меняют расход памяти.
Для GB10 с общей памятью используется доступная память Linux: счётчик CUDA
не учитывает вытесняемый файловый кэш. При batch больше одного пропуски от
padding маскируются в функции потерь.

```bash
python -m genie3.distillation.train --config distillation.yaml
```

Для отдельной проверки одного шага и затем запуска на 1000 шагов:

```bash
python -m genie3.distillation.train --config distillation.yaml --max-steps 1 --checkpoint runs/distillation/smoke.pt
python -m genie3.distillation.train --config distillation.yaml --max-steps 1000
```

Обучение использует одну GPU и сохраняет
`runs/distillation/student.pt` каждые `save_every` шагов и в конце.
Для проверочного прогона значения `log_every=10` и `save_every=100`
позволяют отслеживать скорость и продолжать обучение после сбоя.
Продолжение после остановки:

```bash
python -m genie3.distillation.train --config distillation.yaml --resume
```

Возобновление восстанавливает веса и оптимизатор. Поток данных Genie при
этом стартует заново; точное продолжение потребовало бы также сохранить
состояния генераторов данных и RNG.

## Генерация и оценка

`genie3 run` последовательно запускает генерацию и стандартный pipeline
оценки Genie. Для раздельного запуска используйте `genie3 generate`, затем
`genie3 evaluate`, затем `genie3 evaluate --reduce` с тем же `-c`.

Быстрая проверка student на трёх задачах по пять структур:

```bash
genie3 run -c examples/distillation/unconditional.yaml
genie3 run -c examples/distillation/motif.yaml
genie3 run -c examples/distillation/binder.yaml
```

Первый пример генерирует белки длиной 50 и оценивает их через ESMFold.
Второй использует `22_1BCF` из MotifBench. Третий использует `01_bhrf1`
из BinderBench; ProteinMPNN подбирает последовательность, ColabFold
оценивает комплекс.

Для сопоставления всех режимов создайте matched-конфигурации:

```bash
python scripts/distillation/make_comparison.py
```

Скрипт создаёт 15 YAML-файлов в `results/pdd/comparison_configs`:
Genie/DDIM при `NFE=100` и `10`, flow teacher при `NFE=100` и `10`,
student при `NFE=10` для каждого из трёх бенчмарков. Запустите
`genie3 run -c <YAML>` для каждого файла. Выходные каталоги разделены.
Опция `--full` убирает ограничение `selections` и включает все задачи
MotifBench и BinderBench. Без неё используются пробные задачи из Genie.

Изменение student `NFE` требует `L=N/NFE <= L_max`. Sampler проверяет `N`
checkpoint студента. Flow sampler использует детерминированный Эйлер;
исходный DDIM сохраняет свои параметры направления и шума для честного
сравнения штатного метода. Ускорение и качество измеряются на сервере.
