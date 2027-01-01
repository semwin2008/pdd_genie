"""Mark benchmark CSV columns with their interpretation direction."""

import argparse
import csv
from pathlib import Path


IDENTIFIERS = {"benchmark", "model", "nfe", "complete"}
NEUTRAL = {
    "designs_requested", "evaluated_predictions", "evaluated_designs",
    "generation_sample_count", "evaluation_generated_sequences",
    "evaluation_predicted_structures", "mean_rank", "mean_model_id",
    "mean_seed", "mean_len", "mean_binder_len", "mean_n_target_hotspot",
    "mean_n_target_hotspot_near_hit",
}
HIGHER = {
    "mean_sctm", "mean_ptm", "mean_iptm", "mean_actifptm",
    "mean_binder_ptm", "mean_target_ptm", "mean_per_chain_target_ptm",
    "mean_target_hotspot_coverage", "mean_n_target_hotspot_hit",
}
LOWER = {"mean_n_target_hotspot_miss"}


def label(column: str) -> str:
    if column[:2] in {"↑ ", "↓ ", "↔ "}:
        column = column[2:]
    if column in IDENTIFIERS:
        return column
    if column in NEUTRAL or "pct_" in column:
        return f"↔ {column}"
    if (column in LOWER or "seconds" in column or "rmsd" in column
            or "_pae" in column or "_missing_atom" in column):
        return f"↓ {column}"
    if (column in HIGHER or column.startswith("mean_avg_") and column.endswith("plddt")
            or column.endswith("_success_predictions")
            or column.endswith("_success_designs")
            or "_success_unique_tm_" in column
            or column.startswith("success_")):
        return f"↑ {column}"
    raise ValueError(f"No justified improvement direction for {column}")


def relabel_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        rows = list(reader)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[label(column) for column in columns])
        writer.writeheader()
        for row in rows:
            writer.writerow({label(column): value for column, value in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    for file in args.files:
        relabel_csv(file)
