#!/usr/bin/env python3
"""Make a tiny runnable AFDB-format training set from PDBs shipped in the repo."""

import argparse
import csv
import gzip
import shutil
from pathlib import Path

from Bio.PDB import PDBParser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/train/quickstart")
    parser.add_argument("--limit", type=int, default=16)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = (root / args.output).resolve()
    pdb_dir = output / "pdbs"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    sources = [
        root / "data/design/binder_design/binderbench/targets/pdb",
        root / "data/design/motif_scaffolding/motifbench/motifs",
        root / "data/design/motif_scaffolding/rsvf/motifs",
    ]
    structure_parser = PDBParser(QUIET=True)
    records = []
    for source in sources:
        for path in sorted(source.glob("*.pdb")):
            try:
                structure = structure_parser.get_structure(path.stem, str(path))
                length = sum(
                    1 for residue in structure.get_residues()
                    if residue.id[0] == " "
                )
            except Exception:
                continue
            if length < 20 or length > 256:
                continue
            name = f"{source.parent.name}_{path.stem}"
            records.append((name, length, path))
    records = records[: args.limit]
    if not records:
        raise RuntimeError("No usable PDB files found in repository design assets")

    with (output / "info.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "seqLen", "pLDDT"])
        for name, length, source in records:
            destination = pdb_dir / f"{name}.pdb.gz"
            with source.open("rb") as src, gzip.open(destination, "wb") as dst:
                shutil.copyfileobj(src, dst)
            # This field only gates AFDBDataGenerator filtering. Set the quickstart
            # YAML min_plddt to 0 because these example PDBs are not AFDB predictions.
            writer.writerow([name, length, 0])
    print(f"Prepared {len(records)} examples at {output}")


if __name__ == "__main__":
    main()
