# Дистилляция Genie с Parallel Decoding Distillation

Реализация основана на коде Genie из коммита `87124c12c0a341810ccc01aeb5c391c32164863a`
и `prompt.md` этой версии. Команды ниже выполняются **из корня репозитория**.
Обучение и оценка рассчитаны на Linux с NVIDIA GPU; на Windows используйте WSL2
с поддержкой CUDA. `--accelerator cpu` предназначен для небольших проверок.

## Что делает Genie

Genie генерирует координаты белка из гауссовского шума. Один токен представляет
Cα или атом условного фрагмента. Single/pair embeddings кодируют остатки,
геометрию и условия; transformer и блоки IPA обрабатывают их; StructureNet
обновляет локальные системы координат. Последняя линейная проекция предсказывает
поворот и перенос в локальной системе. Выход `model['xl']` — обновлённые
координаты, а предсказание шума в реализации DDPM равно `x - model['xl']`.

Исходное обучение (`GenieRunner.training_step`) использует MSE шума, FAPE и,
для соответствующих задач, дополнительный лосс последовательности. AFDB даёт
мономеры и мотивы, Pinder — комплексы для обучения с условием на target.
Дистилляция использует эти же загрузчики, признаки и маски, но оптимизирует
указанный в задании `L_PD`. Замороженный teacher задаёт целевые скорости.

Для проверки структуры Genie сначала подбирает последовательности ProteinMPNN,
затем предсказывает их структуры ESMFold или комплексы ColabFold, после чего
считает штатные метрики и кластеры FoldSeek. Поэтому NFE в командах ниже считает
**только вызовы backbone генератора**. Вычисления ProteinMPNN и folding оцениваются
отдельно и могут занимать основную часть времени полного бенчмарка.

## Окружение и данные

Ниже команды для свежей Ubuntu 22.04 x86-64 после клонирования репозитория.
На GPU VM сначала проверьте `nvidia-smi`. Для указанной сборки PyTorch
используется драйвер с поддержкой CUDA 12.8 или новее. Отдельный CUDA Toolkit
для обучения и генерации не требуется.

```bash
# На Ubuntu выполните от root или добавьте sudo перед командами apt-get.
apt-get update
apt-get install -y ca-certificates curl wget git build-essential

curl -fL --retry 3 -o /tmp/genie-miniforge.sh \
  https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash /tmp/genie-miniforge.sh -b -p "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda create -y -n genie3 python=3.10 pip
conda activate genie3

python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1
python -m pip install -e .
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name()); print(torch.ones(1, device="cuda") + 1)'
bash scripts/setup/download.sh --weights
```

Для новой SSH-сессии повторите `source "$HOME/miniforge3/etc/profile.d/conda.sh"`
и `conda activate genie3`. Загрузка весов выполняется через `hf` из окружения.
Официальный teacher v1 сохраняется в `pretrained/v1/`.

### Проверка обучения и генерации сразу после клонирования

Подготовьте маленький AFDB-совместимый пример из структуры в репозитории,
сделайте одно обновление студента с официальными весами Genie и запустите
генерацию с параметром NFE:

```bash
python -m unittest discover -s tests -v
python scripts/setup/prepare_distillation_smoke.py
python scripts/train_distillation.py --config results/pdd_smoke/distillation.yaml
python scripts/evaluate_distillation.py \
  --config results/pdd_smoke/distillation.yaml \
  --checkpoint results/pdd_smoke/training/student.ckpt \
  --model both --NFE 4 --teacher-nfe 8 --benchmarks unconditional motifbench \
  --samples 1 --quick --generate-only --outdir results/pdd_smoke/generation
```

Ожидаются `student.ckpt`, по одному PDB на модель и набор и
`results/pdd_smoke/generation/comparison.csv`. Для повторной генерации задайте
новый `--outdir`. Этот запуск проверяет загрузку весов, обучение, checkpoint
и генерацию. Для оценки качества используйте полноценное обучение и folding.

### Обучение на структурах из манифестов

Подготовьте стартовую выборку из двух источников. [EMBL-EBI архивирует AFDB v4
по протеомам](https://www.ebi.ac.uk/pdbe/news/alphafold-database-release-notes).
Для примера используется протеом *Methanocaldococcus jannaschii*.
[Зеркало Pinder 2024-02](https://github.com/pinder-org/pinder/blob/main/src/pinder-core/pinder/core/utils/dataset.py)
отдаёт отдельные PDB по `id`, поэтому архив всего Pinder скачивать не требуется.

```bash
bash scripts/setup/download.sh --data
mkdir -p data/train/source_archives
archive=UP000000805_243232_METJA_v4.tar
curl -fL --retry 3 -o "data/train/source_archives/$archive" \
  "http://ftp.ebi.ac.uk/pub/databases/alphafold/v4/$archive"
python scripts/setup/prepare_distillation_data.py \
  --afdb-archive "data/train/source_archives/$archive" --max-steps 8
python scripts/train_distillation.py --config data/train/pdd_prepared/distillation.yaml
```

Скрипт берёт до 16 точных совпадений AFDB v4 по `name` и до 128 Pinder
по `id`, по одному Pinder-димеру на кластер. Он проверяет длины и пригодность
для парсера Genie, сохраняет локальные манифесты и отдельный конфиг в
`data/train/pdd_prepared/`. Исходные `info.csv` сохраняются. В примере предел
составляет 192 остатка на структуру или димер. После обучения checkpoint
находится в `results/pdd_training/student.ckpt`.

Для более длинного запуска задайте большее `--max-steps` при подготовке.
Для расширения набора передайте несколько совместимых архивов v4 после
`--afdb-archive`, увеличьте `--afdb-limit` и `--pinder-limit`.
Стартовая выборка проверяет обучение на реальных структурах. Она покрывает
малую часть официальных списков и не воспроизводит исходную предобработку Pinder.

Для полного корпуса стандартный `distillation.yaml` ожидает все выбранные
фильтрами структуры в `data/train/afdbreps_l-512_plddt-70/pdbs/` и
`data/train/pinder/2024-02/filtered_pdbs/`. Google Cloud хранит [полный AFDB v4](https://github.com/google-deepmind/alphafold/tree/main/afdb),
но выдача отдельных объектов на проверенной VM потребовала авторизации.
Для полного Pinder учитывайте [размер официального архива и распаковки](https://pinder-org.github.io/pinder/source/pinder.core.index.html).

### Валидация checkpoint из подготовленного набора

После установки инструментов оценки из следующего раздела выполните:

```bash
python scripts/evaluate_distillation.py \
  --config data/train/pdd_prepared/distillation.yaml \
  --checkpoint results/pdd_training/student.ckpt \
  --model both --NFE 4 --teacher-nfe 8 \
  --benchmarks unconditional motifbench rsvf binderbench \
  --samples 1 --quick --outdir results/pdd_prepared_validation
```

Сводка будет в `results/pdd_prepared_validation/comparison.csv`. Режим
`--quick` проверяет один пример на набор для каждой модели. Для оценки качества
после более длинного обучения увеличьте число образцов и уберите `--quick`.

### Инструменты оценки

Для оценки с ProteinMPNN и ESMFold OpenFold нужно собрать с CUDA Toolkit.
На RTX 50xx системный `nvcc` 12.3, если он есть в образе, не поддерживает
`sm_120`. Для описанного окружения используйте Toolkit 12.8 в Miniforge:

```bash
conda install -y -c nvidia 'cuda-toolkit=12.8'
export CUDA_HOME="$CONDA_PREFIX"
"$CUDA_HOME/bin/nvcc" --version
bash scripts/setup/setup.sh --skip-colabfold
conda deactivate
conda activate genie3
```

Для BinderBench установите ColabFold в отдельное окружение. Такой запуск
использует subprocess, а зависимости CUDA для JAX и PyTorch остаются в своих
окружениях:

```bash
bash scripts/setup/setup_colabfold_pdd.sh
export GENIE3_COLABFOLD_BATCH="$PWD/packages/colabfold-pdd/colabfold_batch"
```

В новой SSH-сессии повторите этот `export` из корня проекта. Установщик Genie
пишет подробный вывод в `logs/setup/`. ESMFold и ColabFold скачивают веса при
первом запуске. Загрузка ESMFold использует отображение checkpoint в память
и загружает ESM-2 сразу в FP16, чтобы снизить пиковый расход RAM.

Проверка пути от генерации до `info.csv` после короткого обучения:

```bash
python scripts/evaluate_distillation.py \
  --config results/pdd_smoke/distillation.yaml \
  --checkpoint results/pdd_smoke/training/student.ckpt \
  --model both --NFE 4 --teacher-nfe 8 \
  --benchmarks unconditional motifbench rsvf binderbench \
  --samples 1 --quick --outdir results/pdd_smoke/evaluation
```

Если ставили только ESMFold, исключите `binderbench` из команды. Режим
`--quick` выбирает одну длину или задачу на набор и одну последовательность
ProteinMPNN на структуру. В BinderBench он также задаёт одну модель AlphaFold
с одним recycle.

Наборы задач уже находятся в репозитории:

| Набор | Условия | Проверка |
|---|---|---|
| unconditional | Только длина: 100, 200, 300 остатков | ProteinMPNN + ESMFold |
| motifbench | 30 задач с фиксированными мотивами | ProteinMPNN + ESMFold |
| rsvf | 15 задач с комбинациями мотивов RSVF | ProteinMPNN + ESMFold |
| binderbench | 10 задач с target и hotspot | ProteinMPNN + ColabFold |

По умолчанию скрипт использует все задачи набора. Параметр `--samples` задаёт количество
образцов на каждую длину или задачу, а не на весь набор. Набор с пятью образцами
на задачу подходит для проверки запуска; для сравнения качества увеличьте
число образцов и повторите сравнение с несколькими seed.

## Конфигурация и обучение

Основной файл — `distillation.yaml`:

| Поле | Назначение |
|---|---|
| `teacher.config`, `teacher.checkpoint` | Конфигурация и веса исходного Genie |
| `BATCH_SIZE` | Число структур в одном пакете каждого генератора данных |
| `LR` | Скорость обучения Adam |
| `N` | Число интервалов сетки и линейных голов студента |
| `L_min` | Шаг выбора начального индекса: `n=L_min*randint(0,N/L_min)` |
| `L_max` | Максимальная длина окна голов от `n`; у конца сетки окно обрезается |
| `NFE` | Значение по умолчанию и проверка конфигурации; CLI оценки задаёт своё |
| `teacher_substeps` | Число шагов teacher внутри одного целевого интервала |
| `time_grid` | Необязательная сетка из N+1 строго возрастающих чисел от 0 до 1 |
| `max_steps`, `checkpoint_every_n_step` | Число обновлений и частота сохранения |
| `accumulate_grad_batches` | Накопление градиентов; эффективный batch умножается на это число |
| `data` | Источники, веса смеси, длины и распределения условных задач Genie |

По умолчанию половина пакетов берётся из AFDB (unconditional и motif), половина
из Pinder (target). Это стартовая конфигурация дистилляции, её качество нужно
измерить. Уменьшайте длины, batch или `max_n_token` при нехватке GPU-памяти.
Маски паддинга поддерживаются, поэтому BATCH_SIZE может быть больше единицы.

```bash
python scripts/train_distillation.py --config distillation.yaml
```

Обучение использует один GPU. `results/pdd_training/logs/` содержит CSV с лоссом.
Периодические Lightning checkpoints находятся в `results/pdd_training/checkpoints/`.
После завершения сохраняется **несжатый** `results/pdd_training/student.ckpt`.
Он содержит все N голов, backbone, архитектуру Genie, временную сетку и
конфигурацию PDD; также сохраняются optimizer, шаг, состояние загрузчика и RNG.
Веса teacher в student checkpoint не дублируются. Fusion при сохранении не происходит.

Продолжить прерванный запуск с тем же `distillation.yaml`:

```bash
python scripts/train_distillation.py --config distillation.yaml \
  --resume results/pdd_training/checkpoints/last.ckpt
```

Для возобновления нужны исходные веса teacher и тот же набор данных. Проверяется
совпадение конфигурации. Для student inference достаточно собственного checkpoint:
архитектура и веса находятся внутри него, файлы весов teacher не загружаются.

## Сравнение teacher и student

Запустить генерацию и штатную оценку на всех четырёх наборах:

```bash
python scripts/evaluate_distillation.py --config distillation.yaml \
  --checkpoint results/pdd_training/student.ckpt \
  --model both --NFE 4 --teacher-nfe 100 \
  --benchmarks unconditional motifbench rsvf binderbench \
  --samples 5 --seed 100 --outdir results/pdd_nfe4_seed100
```

Здесь student делает ровно 4 вызова backbone, teacher — 100. NFE относится к
интегрированию структуры: дополнительных вызовов Genie для декодирования
последовательности нет, обе модели используют одинаковый ProteinMPNN при оценке.
У teacher используется детерминированный DDIM (`eta=0`, `direction_scale=1`),
чтобы сравнивать одну и ту же диффузионную ODE. Это отличается от рекомендованных
в исходных примерах Genie task-specific `direction_scale=0.8/0.1/0.0`;
результаты этого сравнения нельзя выдавать за воспроизведение их метрик.

Для другой скорости повторно обучать student не требуется:

```bash
python scripts/evaluate_distillation.py --config distillation.yaml \
  --checkpoint results/pdd_training/student.ckpt \
  --model student --NFE 8 --benchmarks unconditional motifbench \
  --samples 5 --seed 100 --outdir results/pdd_nfe8_seed100
```

При N=64, L_min=1, L_max=64 допустимы NFE=1,2,4,8,16,32,64.
В общем случае NFE должен делить N; L=N/NFE должен быть кратен L_min и не
превышать L_max. Недопустимые значения отклоняются до генерации. Проверка использует
конфигурацию из сохранённого student, даже если текущий YAML уже отредактирован.

Быстрая проверка только генерации без ProteinMPNN/folding:

```bash
python scripts/evaluate_distillation.py --config distillation.yaml \
  --checkpoint results/pdd_training/student.ckpt --model both --NFE 4 \
  --teacher-nfe 100 --benchmarks unconditional --samples 1 \
  --generate-only --outdir results/pdd_generation_check
```

Каждый запуск требует новую `--outdir` для каждой пары модель/набор:
существующие результаты не перезаписываются. Teacher можно запустить отдельно
через `--model teacher` (student checkpoint тогда не требуется).
Загрузка модели, генерация, folding и reduce запускаются в отдельных процессах,
чтобы освобождать GPU-память между этапами.

## Где смотреть результаты

```text
results/pdd_nfe4_seed100/
  comparison.csv
  comparison.json
  unconditional/teacher_nfe100/
  unconditional/student_nfe4/
  motifbench/teacher_nfe100/
  motifbench/student_nfe4/
  rsvf/...
  binderbench/...
```

В каждой папке модели сохраняются разрешённый `experiment.yaml`, параметры
сравнения `comparison.json`, `generation_stats/main_rank_0.json` с временем
генерации и исходные PDB. У условных задач PDB и `results` расположены в
подпапках отдельных задач. CSV сравнения содержит число сгенерированных и
оценённых структур, средние доступных метрик и количество строк файлов успехов.
Файл времени генерации включает fusion и запись выходов, но не folding.
Столбцы отсутствуют, если оценка не запускалась или метрика недоступна.

Для unconditional основная метрика — `scrmsd` (меньше лучше), успех `scrmsd<2 Å`.
Для motif сравнивайте также `motif_calpha_rmsd`, `motif_backbone_rmsd`,
`motif_allatom_rmsd` и три штатных
критерия успеха scaffold. Для binder смотрите `complex_scrmsd`, `binder_ptm`,
`min_interface_pae` и `results/v0_success/success_info.csv`. Кластеры FoldSeek
внутри `results` позволяют сравнить разнообразие. Это вычислительная проверка,
экспериментальная валидация связывания в этот процесс не входит.

Если folding прервался, повторите его для сохранённого эксперимента:

```bash
genie3 evaluate -c results/pdd_nfe4_seed100/unconditional/student_nfe4/experiment.yaml
genie3 evaluate --reduce -c results/pdd_nfe4_seed100/unconditional/student_nfe4/experiment.yaml
```

При отдельном повторе оценки общий `comparison.csv` автоматически не обновляется;
используйте обновлённые CSV в `results` соответствующего эксперимента.

## Как реализованы скорости, индексы и fusion

Время PDD `u` идёт от шума к структуре; время Genie равно `1-u`. Для исходной
косинусной сетки с T шагами:

```text
omega = pi*T/(2*(T+1))
alpha(u) = cos((1-u)*omega), sigma(u) = sin((1-u)*omega)
A = alpha'/alpha, B = sigma' - A*sigma
v = A*x + B*eps, eps = x - model['xl']
```

В целочисленных точках это совпадает с расписанием `diffusion/schedule.py`.
Используется исходная центрированная система координат Genie. В последнем
геометрическом слое `model['xl'] = p + R*(W*s+b)`. Backbone выдаёт `s`, локальную
систему `(R,p)` и расширенный латент
`[B*s, B*R^T*(x-p), A*R^T*x, B]`. Линейная голова скорости имеет веса
`[-W, I, I, -b]`, после неё локальный вектор умножается на R. Таким образом
teacher и каждая начальная голова student точно представляют скорость
оригинального Genie, с погрешностью вычислений float32. Сохраняется вращательная
эквивариантность; головы не заменяют локальные системы глобальной проекцией.
Параметры backbone копируются из teacher; неиспользуемая финальная проекция и
sequence head заморожены. Все активные параметры backbone и N голов обучаются.
Dropout при дистилляции отключён у обеих моделей, градиенты student включены.

`n` и `k` выбираются независимо для каждого образца. Для согласованных времён
исправлены два смещения индексов в формулах `prompt.md`:

1. Состояние в t_k получается суммированием интервалов **n,...,k-1**. При k=n
   сумма пуста и X_k=X_n. Сумма до k включительно дала бы состояние в t_(k+1).
2. При fusion голов n,...,n+L-1 знаменатель равен **t_(n+L)-t_n**. Иначе веса
   не суммировались бы в 1, а при L=1 возникло бы деление на ноль.

Продвижение student до X_k и целевая интеграция teacher не имеют градиента.
Teacher делает `teacher_substeps` детерминированных DDIM-подшагов между t_k
и t_(k+1); целевая средняя скорость — разность концов, делённая на длительность.
Loss — MSE выбранной головы k по допустимым атомам, с нормировкой по каждой
структуре, затем усреднением по пакету. Условия target/motif передаются как
признаки Genie; отдельное жёсткое закрепление атомов в траектории не добавляется.

При inference вначале вычисляются веса fused-голов отдельно для каждого блока
сетки: `W_fused = sum(dt_i*W_i)/sum(dt_i)`. Затем каждый шаг вызывает backbone
один раз и **одну** fused-голову; все N голов не вычисляются. Fusion корректен
и для неравномерной сетки и не меняет сохранённые параметры. Интегратор студента —
Эйлер с шагом, равным длительности соответствующего блока.

## Проверки реализации

После установки окружения:

```bash
python -m unittest discover -s tests -v
```

Тесты используют уменьшенную архитектуру из реальных модулей Genie с тестовыми
весами. Они проверяют соответствие расписания, преобразование исходного выхода
в скорость и DDIM-переход, fusion на неравномерной сетке, точное число NFE,
градиенты student при замороженном teacher, маски паддинга и загрузку всех голов
из checkpoint без внешних файлов teacher. Такие проверки подтверждают работу
реализации, качество дистилляции оценивается только обучением на настоящих данных.
