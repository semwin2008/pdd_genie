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

config=data/train/pdd_prepared/distillation.train.yaml
if [ ! -f "$config" ]; then
    config=data/train/pdd_prepared/distillation.yaml
fi
if [ ! -f "$config" ]; then
    echo "Missing configuration or checkpoint; run setup.sh and train.sh first" >&2
    exit 1
fi
training_outdir="$(python -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["outdir"])' "$config")"
checkpoint="${PDD_STUDENT_CHECKPOINT:-$training_outdir/student.ckpt}"
if [ ! -f "$checkpoint" ]; then
    echo "Missing student checkpoint $checkpoint; run train.sh first" >&2
    exit 1
fi
echo "Evaluating student checkpoint: $checkpoint"
export GENIE3_COLABFOLD_BATCH="$ROOT/packages/colabfold-pdd/colabfold_batch"
if [ ! -x "$GENIE3_COLABFOLD_BATCH" ]; then
    echo "Missing ColabFold launcher; run bash scripts/distillation/setup.sh first" >&2
    exit 1
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

python -m unittest discover -s tests -v
outdir="${PDD_TEST_OUTDIR:-results/pdd_validation_$(date +%Y%m%d_%H%M%S)}"
case "${PDD_TEST_MODE:-broad}" in
    broad) eval_options=(--fast-folding) ;;
    quick) eval_options=(--quick) ;;
    full) eval_options=() ;;
    *) echo "PDD_TEST_MODE must be broad, quick, or full" >&2; exit 1 ;;
esac
task_options=()
if [ -n "${PDD_TEST_MAX_TASKS:-}" ]; then
    task_options=(--max-tasks "$PDD_TEST_MAX_TASKS")
fi
student_nfe="${PDD_STUDENT_NFE:-$(python -c 'import yaml; print(yaml.safe_load(open("distillation.yaml", encoding="utf-8"))["NFE"])')}"
python scripts/evaluate_distillation.py \
    --config "$config" --checkpoint "$checkpoint" \
    --model both --NFE "$student_nfe" --student-solver "${PDD_STUDENT_SOLVER:-euler}" \
    --teacher-nfe "${PDD_TEACHER_NFE:-100}" \
    --teacher-solver "${PDD_TEACHER_SOLVER:-ddim}" \
    --teacher-schedule "${PDD_TEACHER_SCHEDULE:-native}" \
    --benchmarks unconditional motifbench rsvf binderbench \
    --samples "${PDD_TEST_SAMPLES:-1}" "${eval_options[@]}" "${task_options[@]}" --outdir "$outdir"
echo "Validation complete: $outdir/comparison.csv"
