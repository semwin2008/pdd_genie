#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set +u
eval "$(conda shell.bash hook)"
ENV_NAME=genie3-colabfold
if ! conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
    conda create -y -n "$ENV_NAME" python=3.10 pip
fi
conda activate "$ENV_NAME"
set -u
python -m pip install 'colabfold[alphafold]==1.6.3' 'jax[cuda12]==0.6.2'
env -u LD_LIBRARY_PATH python -c 'import jax; print(jax.devices("gpu"))'

# The solver runs in its own environment because JAX and Torch need different cuDNN builds.
mkdir -p "$ROOT/packages/colabfold-pdd"
launcher="$ROOT/packages/colabfold-pdd/colabfold_batch"
{
    printf '#!/bin/bash\n'
    printf 'unset LD_LIBRARY_PATH\n'
    printf 'export XDG_CACHE_HOME="${XDG_CACHE_HOME:-%s/packages/.cache/xdg-cache}"\n' "$ROOT"
    printf 'exec %q run --no-capture-output -n %q colabfold_batch "$@"\n' "$CONDA_EXE" "$ENV_NAME"
} > "$launcher"
chmod +x "$launcher"
printf 'export GENIE3_COLABFOLD_BATCH=%q\n' "$launcher"
