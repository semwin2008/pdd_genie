"""Prepare a small local fixture to verify PDD training on a fresh checkout."""

import csv
import gzip
from pathlib import Path

import yaml


def main():
    output = Path("results/pdd_smoke")
    data = output / "data"
    pdbs = data / "pdbs"
    pdbs.mkdir(parents=True, exist_ok=True)
    fixture = Path("data/design/motif_scaffolding/motifbench/motifs/22_1BCF.pdb")
    indices = {}
    with gzip.open(pdbs / "fixture.pdb.gz", "wt", encoding="ascii") as stream:
        for line in fixture.read_text(encoding="ascii").splitlines():
            if not line.startswith("ATOM  ") or line[17:20] == "UNK":
                continue
            index = indices.setdefault(line[21:27], len(indices) + 1)
            stream.write(f"{line[:22]}{index:4d} {line[27:]}\n")
        stream.write("END\n")
    with (data / "info.csv").open("w", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream)
        writer.writerow(["name", "seqLen", "pLDDT"])
        writer.writerow(["fixture", len(indices), 0])

    config = yaml.safe_load(Path("distillation.yaml").read_text(encoding="utf-8"))
    config.update(
        outdir=str(output / "training"), N=8, L_min=1, L_max=8, NFE=4,
        BATCH_SIZE=1, max_steps=1, teacher_substeps=2, checkpoint_every_n_step=1,
    )
    config["data"]["dataset"] = {
        "fixture": {
            "source": "afdb",
            "datadir": str(data),
            "weight": 1.0,
            "min_n_res": 1,
            "min_plddt": 0,
            "assignment": {"unconditional_task": 1.0},
        }
    }
    config_path = output / "distillation.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(config_path)


if __name__ == "__main__":
    main()
