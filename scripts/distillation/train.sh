#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
CONDA_ROOT="${PDD_CONDA_ROOT:-$HOME/miniforge3}"
if [ ! -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]; then
    echo "Run bash scripts/distillation/setup.sh first" >&2
    exit 1
fi
set +u
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate genie3
set -u

config=data/train/pdd_prepared/distillation.yaml
if [ ! -f "$config" ]; then
    echo "Missing $config; preparing AFDB/Pinder data now." >&2
    bash scripts/distillation/prepare_data.sh
fi
run_config=data/train/pdd_prepared/distillation.train.yaml
python scripts/distillation/build_train_config.py --prepared "$config" --output "$run_config"
python scripts/train_distillation.py --config "$run_config" "$@"
training_outdir="$(python -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["outdir"])' "$run_config")"
echo "Training complete: $training_outdir/student.ckpt"
