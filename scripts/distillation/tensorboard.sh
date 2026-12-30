#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
CONDA_ROOT="${PDD_CONDA_ROOT:-$HOME/miniforge3}"
if [ ! -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]; then
    echo "Miniforge is missing; run bash scripts/distillation/setup.sh first" >&2
    exit 1
fi

set +u
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate genie3
set -u
if ! command -v tensorboard >/dev/null 2>&1; then
    python -m pip install tensorboard
fi

training_outdir="$(python -c 'import pathlib, yaml; print((pathlib.Path(yaml.safe_load(open("distillation.yaml", encoding="utf-8"))["outdir"]) / "tensorboard").resolve())')"
exec tensorboard --logdir "${PDD_TENSORBOARD_LOGDIR:-$training_outdir}" \
    --host 127.0.0.1 --port "${PDD_TENSORBOARD_PORT:-6006}"
