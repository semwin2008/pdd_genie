"""Aggregate every numeric benchmark metric across matched PDD comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from metric_directions import label


CONDITIONS = (
    ("genie_ddim", 100),
    ("genie_ddim", 10),
    ("flow_teacher", 100),
    ("flow_teacher", 10),
    ("student", 10),
)
PROBLEM = {"unconditional": None, "motif": "22_1BCF", "binder": "01_bhrf1"}
SUCCESS_FILES = {
    "unconditional": {"success": "successful_generation_info.csv"},
    "motif": {
        "backbone_success": "successful_backbone_generation_info.csv",
        "allatom_success": "successful_allatom_generation_info.csv",
        "strict_success": "successful_allatom_strict_generation_info.csv",
    },
    "binder": {"v0_success": "v0_success/success_info.csv"},
}
CLUSTER_FILES = {
    "unconditional": {"success": "successful_generations_cluster.csv"},
    "motif": {
        "backbone_success": "successful_backbone_generations_cluster.csv",
        "allatom_success": "successful_allatom_generations_cluster.csv",
        "strict_success": "successful_allatom_strict_generations_cluster.csv",
    },
}


def read_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None


def add_json_metrics(row: dict, path: Path, prefix: str, names: tuple[str, ...]):
    if not path.is_file():
        return
    data = json.loads(path.read_text())
    for name in names:
        if isinstance(data.get(name), (int, float)):
            row[f"{prefix}{name}"] = data[name]


def summarize(root: Path, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    for benchmark, problem in PROBLEM.items():
        rows = []
        raw_frames = []
        for model, nfe in CONDITIONS:
            name = f"{benchmark}_{model}_{nfe}"
            experiment_dir = root / name
            task_dir = experiment_dir / problem if problem else experiment_dir
            results_dir = task_dir / "results"
            info = read_csv(results_dir / "info.csv")
            row = {"benchmark": benchmark, "model": model, "nfe": nfe,
                   "complete": (results_dir / "eval.done").is_file(),
                   "designs_requested": 5}
            if info is not None:
                row["evaluated_predictions"] = len(info)
                row["evaluated_designs"] = info["domain"].nunique() if "domain" in info else None
                for column in info.select_dtypes(include="number"):
                    if column != "resample_id":
                        value = info[column].mean()
                        row[f"mean_{column}"] = None if pd.isna(value) else float(value)
                raw = info.copy()
                raw.insert(0, "benchmark", benchmark)
                raw.insert(1, "generator", model)
                raw.insert(2, "nfe", nfe)
                raw_frames.append(raw)
            for label, filename in SUCCESS_FILES[benchmark].items():
                successes = read_csv(results_dir / filename)
                row[f"{label}_predictions"] = len(successes) if successes is not None else None
                row[f"{label}_designs"] = (successes["domain"].nunique()
                                               if successes is not None and "domain" in successes
                                               else None)
            for label, filename in CLUSTER_FILES.get(benchmark, {}).items():
                clusters = read_csv(results_dir / filename)
                if clusters is not None:
                    for threshold in ("0_5", "0_6", "0_8"):
                        column = f"tm_{threshold}_cluster_id"
                        if column in clusters:
                            row[f"{label}_unique_tm_{threshold}"] = clusters[column].nunique()
            add_json_metrics(row, experiment_dir / "generation_stats/main_rank_0.json",
                             "generation_", ("batch_seconds_total", "sample_count",
                                             "first_batch_seconds", "compile_warmup_seconds"))
            if row.get("generation_sample_count"):
                row["generation_seconds_per_sample"] = (
                    row["generation_batch_seconds_total"] / row["generation_sample_count"])
            add_json_metrics(row, task_dir / "eval_shards/shard_0_of_1/evaluation_map_stats.json",
                             "evaluation_", ("map_seconds", "fold_seconds", "fold_model_init_seconds",
                                             "inverse_fold_seconds", "generated_sequences",
                                             "predicted_structures"))
            rows.append(row)
        pd.DataFrame(rows).rename(columns=label).to_csv(
            outdir / f"{benchmark}_summary.csv", index=False)
        if raw_frames:
            pd.concat(raw_frames, ignore_index=True).to_csv(
                outdir / f"{benchmark}_predictions.csv", index=False)
        print(f"{benchmark}: {sum(bool(row['complete']) for row in rows)}/5 complete")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("runs/benchmarks/results"))
    parser.add_argument("--outdir", type=Path, default=Path("runs/benchmarks/report"))
    args = parser.parse_args()
    summarize(args.results_root, args.outdir)


if __name__ == "__main__":
    main()
