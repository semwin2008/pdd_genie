"""Combine the twenty N=100 benchmark runs into one comparison CSV."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for nfe in (100, 10, 5, 2, 1):
        for mode in ("teacher_ddim", "teacher_euler", "student_0", "student_5k"):
            source = args.root / f"{mode}_nfe{nfe}" / "comparison.csv"
            with source.open(newline="", encoding="utf-8") as stream:
                batch = list(csv.DictReader(stream))
            if len(batch) != 4:
                raise ValueError(f"Expected four benchmark rows in {source}; got {len(batch)}")
            for row in batch:
                if int(row["generated"]) != 3 or int(row["evaluated"]) != 3:
                    raise ValueError(f"Incomplete evaluation in {source}: {row}")
                rows.append({"mode": mode, **row})
    fields = sorted(set().union(*(row.keys() for row in rows)))
    fields.remove("mode")
    fields.remove("benchmark")
    fields.remove("NFE")
    fields = ["benchmark", "mode", "NFE", *fields]
    destination = args.root / "comparison.csv"
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {destination}")


if __name__ == "__main__":
    main()
