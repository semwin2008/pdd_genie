"""Mark benchmark CSV columns with their interpretation direction."""

import argparse
import csv
from pathlib import Path


IDENTIFIERS = {"benchmark", "model", "nfe", "complete"}
NEUTRAL = {"designs_requested", "generation_sample_count", "mean_rank",
           "mean_model_id", "mean_seed", "mean_len", "mean_binder_len",
           "mean_n_target_hotspot"}


def label(column: str) -> str:
    if column[:2] in {"↑ ", "↓ ", "↔ "}:
        column = column[2:]
    if column in IDENTIFIERS:
        return column
    if column in NEUTRAL or "pct_" in column:
        return f"↔ {column}"
    if ("seconds" in column or "rmsd" in column or "_pae" in column
            or "_missing_atom" in column or column.endswith("_miss")):
        return f"↓ {column}"
    return f"↑ {column}"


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
