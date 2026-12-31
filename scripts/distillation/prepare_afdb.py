"""Download a small disjoint AFDB training subset from official structure URLs."""

import argparse
import csv
import gzip
import random
from pathlib import Path
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/train/afdbreps_l-512_plddt-70/info.csv")
    parser.add_argument("--outdir", default="data/train/pdd_afdb")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()
    if args.count < 1 or args.max_length < 20:
        raise ValueError("count must be positive and max-length at least 20")
    outdir = Path(args.outdir)
    pdbdir = outdir / "pdbs"
    pdbdir.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, newline="") as handle:
        candidates = [row for row in csv.DictReader(handle)
                      if 20 <= int(row["seqLen"]) <= args.max_length
                      and float(row["pLDDT"]) >= 80]
    random.Random(args.seed).shuffle(candidates)
    selected = []
    for row in candidates:
        name = row["name"]
        path = pdbdir / f"{name}.pdb.gz"
        if not path.exists():
            try:
                with urlopen(f"https://alphafold.ebi.ac.uk/files/{name}.pdb", timeout=30) as response:
                    content = response.read()
                if not content.startswith((b"HEADER", b"TITLE ", b"COMPND")):
                    raise ValueError("response is not a PDB")
                with gzip.open(path, "wb") as handle:
                    handle.write(content)
            except Exception as exc:
                print(f"skip {name}: {exc}", flush=True)
                continue
        selected.append(row)
        if len(selected) % 20 == 0:
            print(f"downloaded {len(selected)}/{args.count}", flush=True)
        if len(selected) == args.count:
            break
    if len(selected) < args.count:
        raise RuntimeError(f"Only {len(selected)} of {args.count} structures available")
    with open(outdir / "info.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "seqLen", "pLDDT"])
        writer.writeheader()
        writer.writerows(selected)
    print(f"Ready: {outdir} ({len(selected)} structures)")


if __name__ == "__main__":
    main()
