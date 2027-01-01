#!/usr/bin/env bash
set -uo pipefail

runner_pid="${1:?Usage: finalize_comparison.sh RUNNER_PID}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

while kill -0 "$runner_pid" 2>/dev/null; do
    sleep 30
done

mkdir -p runs/benchmarks/retry_logs
printf 'experiment\texit_code\n' > runs/benchmarks/binder_retry_status.tsv
for config in runs/benchmarks/configs/binder_*.yaml; do
    [ -f "$config" ] || continue
    name="$(basename "$config" .yaml)"
    problem_dir="runs/benchmarks/results/$name/01_bhrf1"
    if [ -f "$problem_dir/results/eval.done" ]; then
        continue
    fi

    # Preserve incomplete fold artifacts, then re-evaluate the same generated PDBs.
    suffix="$(date +%s)"
    for directory in \
        "$problem_dir/eval_shards/shard_0_of_1/structures" \
        "$problem_dir/eval_shards/shard_0_of_1/sequences" \
        "$problem_dir/structures" \
        "$problem_dir/sequences"; do
        if [ -e "$directory" ]; then
            mv "$directory" "$directory.failed_$suffix"
        fi
    done
    rm -f "$problem_dir/.shard_markers/evaluate_shard_0_of_1.done"

    echo "Retrying binder evaluation: $name"
    genie3 evaluate -c "$config" > "runs/benchmarks/retry_logs/$name.map.log" 2>&1
    code=$?
    if [ "$code" -eq 0 ]; then
        genie3 evaluate --reduce -c "$config" > "runs/benchmarks/retry_logs/$name.reduce.log" 2>&1
        code=$?
    fi
    printf '%s\t%s\n' "$name" "$code" >> runs/benchmarks/binder_retry_status.tsv
    echo "Finished $name (exit $code)"
done

python scripts/distillation/summarize_comparison.py
