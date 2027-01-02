#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
CONDA_ROOT="${PDD_CONDA_ROOT:-$HOME/miniforge3}"
set +u
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate genie3
set -u
export GENIE3_COLABFOLD_BATCH="$ROOT/packages/colabfold-pdd/colabfold_batch"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
config=data/train/pdd_prepared/distillation.train.yaml
training=results/pdd_training_n100
out="${PDD_N100_EVAL_OUTDIR:-results/pdd_n100_comparison}"
mkdir -p "$out"
python scripts/distillation/save_untrained_student.py --config "$config" --output "$training/student_step0.ckpt"
for nfe in 100 10 5 2 1; do
  for mode in teacher_ddim teacher_euler student_0 student_5k; do
    case "$mode" in
      teacher_ddim) args=(--model teacher --teacher-nfe "$nfe" --teacher-solver ddim --teacher-schedule continuous) ;;
      teacher_euler) args=(--model teacher --teacher-nfe "$nfe" --teacher-solver euler --teacher-schedule continuous) ;;
      student_0) args=(--model student --NFE "$nfe" --checkpoint "$training/student_step0.ckpt") ;;
      student_5k) args=(--model student --NFE "$nfe" --checkpoint "$training/student.ckpt") ;;
    esac
    echo "START $mode NFE=$nfe $(date -u +%FT%TZ)"
    python scripts/evaluate_distillation.py --config "$config" --NFE "$nfe" \
      --benchmarks unconditional motifbench rsvf binderbench --samples 3 --quick \
      --seed 100 --outdir "$out/${mode}_nfe${nfe}" "${args[@]}" \
      > "$out/${mode}_nfe${nfe}.log" 2>&1
    echo "DONE $mode NFE=$nfe $(date -u +%FT%TZ)"
  done
done
python scripts/distillation/merge_n100_results.py --root "$out"
