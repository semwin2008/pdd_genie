#!/usr/bin/env bash
set -euo pipefail
stage="checking GPU"
trap 'status=$?; echo "Distillation setup failed during: $stage (exit $status)" >&2; exit "$status"' ERR

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA driver and nvidia-smi are required" >&2
    exit 1
fi
nvidia-smi >/dev/null

if [ "$(id -u)" -eq 0 ]; then
    APT=(apt-get)
elif command -v sudo >/dev/null 2>&1; then
    APT=(sudo apt-get)
else
    echo "Run as root or install sudo for apt packages" >&2
    exit 1
fi
stage="installing system packages"
"${APT[@]}" update
"${APT[@]}" install -y ca-certificates curl wget git build-essential

CONDA_ROOT="${PDD_CONDA_ROOT:-$HOME/miniforge3}"
if [ ! -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]; then
    stage="installing Miniforge"
    installer="$(mktemp /tmp/genie-miniforge.XXXXXX.sh)"
    trap 'rm -f "$installer"' EXIT
    curl -fL --retry 3 -o "$installer" \
        https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash "$installer" -b -p "$CONDA_ROOT"
    rm -f "$installer"
    trap - EXIT
fi

set +u
source "$CONDA_ROOT/etc/profile.d/conda.sh"
set -u
if ! conda env list | awk '{print $1}' | grep -Fxq genie3; then
    stage="creating Conda environment"
    conda create -y -n genie3 python=3.10 pip
fi
set +u
conda activate genie3
set -u

stage="installing PyTorch and Genie"
python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.7.1'
python -m pip install -e .
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name()); print(torch.ones(1, device="cuda") + 1)'

stage="downloading teacher weights and manifests"
bash scripts/setup/download.sh --weights --data

if [ "${PDD_SKIP_TRAIN_DATA:-0}" != "1" ]; then
    stage="preparing AFDB and Pinder structures"
    bash scripts/distillation/prepare_data.sh
else
    echo "Skipping AFDB/Pinder preparation for teacher-only evaluation"
fi

stage="installing CUDA Toolkit"
if [ ! -x "$CONDA_PREFIX/bin/nvcc" ] || ! "$CONDA_PREFIX/bin/nvcc" --version | grep -q 'release 12.8'; then
    set +u
    conda install -y -c nvidia 'cuda-toolkit=12.8'
    set -u
fi
export CUDA_HOME="$CONDA_PREFIX"
"$CUDA_HOME/bin/nvcc" --version
stage="installing folding tools"
bash scripts/setup/setup.sh --skip-colabfold

set +u
conda deactivate
conda activate genie3
set -u
stage="installing ColabFold"
bash scripts/setup/setup_colabfold_pdd.sh
stage="complete"
echo "Setup complete: data/train/pdd_prepared/distillation.yaml"
