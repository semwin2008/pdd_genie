#!/usr/bin/env bash
set -uo pipefail

train_pid="${1:?Usage: run_after_training.sh TRAIN_PID}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

train_log="runs/distillation/train1000_300_tf32.log"
checkpoint="runs/distillation/student.pt"
config_dir="runs/benchmarks/configs"
log_dir="runs/benchmarks/logs"
mkdir -p "$log_dir"

while kill -0 "$train_pid" 2>/dev/null; do
    sleep 30
done

if ! grep -q '^step=1000 ' "$train_log"; then
    echo "Training did not reach step 1000; see $train_log" >&2
    exit 1
fi

python - "$checkpoint" <<'PY'
import sys
import torch

checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
if checkpoint["step"] != 1000:
    raise SystemExit(f"Expected step 1000, got {checkpoint['step']}")
PY

status_file="runs/benchmarks/status.tsv"
printf 'experiment\texit_code\n' > "$status_file"
for benchmark in unconditional motif binder; do
    for config in "$config_dir"/"${benchmark}_"*.yaml; do
        [ -f "$config" ] || continue
        name="$(basename "$config" .yaml)"
        echo "Running $name" | tee -a "$log_dir/progress.log"
        genie3 run -c "$config" > "$log_dir/$name.log" 2>&1
        code=$?
        printf '%s\t%s\n' "$name" "$code" >> "$status_file"
        echo "Finished $name (exit $code)" | tee -a "$log_dir/progress.log"
    done
done
