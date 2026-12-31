"""Build a small training set from an official AlphaFold proteome archive."""

import argparse
import csv
import gzip
import tarfile
from pathlib import Path
from urllib.request import urlopen


DEFAULT_ARCHIVE = (
    "https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/"
    "UP000000625_83333_ECOLI_v6.tar"
)


def statistics(pdb: bytes):
    residues = set()
    confidence = []
    for line in pdb.decode("ascii", errors="ignore").splitlines():
        if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
            key = (line[21], line[22:27])
            if key not in residues:
                residues.add(key)
                confidence.append(float(line[60:66]))
    return len(residues), sum(confidence) / len(confidence) if confidence else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-url", default=DEFAULT_ARCHIVE)
    parser.add_argument("--outdir", default="data/train/pdd_afdb")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()
    if args.count < 1 or args.max_length < 20:
        raise ValueError("count must be positive and max-length at least 20")
    outdir = Path(args.outdir)
    pdbdir = outdir / "pdbs"
    pdbdir.mkdir(parents=True, exist_ok=True)
    selected = []
    with urlopen(args.archive_url, timeout=60) as response:
        with tarfile.open(fileobj=response, mode="r|") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".pdb.gz"):
                    continue
                name = Path(member.name).name.removesuffix(".pdb.gz")
                stream = archive.extractfile(member)
                if stream is None:
                    continue
                compressed = stream.read()
                try:
                    length, plddt = statistics(gzip.decompress(compressed))
                except (OSError, ValueError):
                    continue
                if not 20 <= length <= args.max_length or plddt < 80:
                    continue
                (pdbdir / f"{name}.pdb.gz").write_bytes(compressed)
                selected.append({"name": name, "seqLen": length, "pLDDT": plddt})
                if len(selected) % 20 == 0:
                    print(f"selected {len(selected)}/{args.count}", flush=True)
                if len(selected) >= args.count:
                    break
    if len(selected) < args.count:
        raise RuntimeError(f"Only {len(selected)} of {args.count} qualifying structures found")
    with open(outdir / "info.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "seqLen", "pLDDT"])
        writer.writeheader()
        writer.writerows(selected)
    print(f"Ready: {outdir} ({len(selected)} structures)")


if __name__ == "__main__":
    main()
