"""Materialize a bounded training subset from the Genie AFDB and Pinder manifests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tarfile
from urllib.parse import quote

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import yaml

from genie3.generation.utils.pdb_utils import create_chain_ids, parse_pdb


AFDB_MANIFEST = Path("data/train/afdbreps_l-512_plddt-70/info.csv")
PINDER_MANIFEST = Path("data/train/pinder/2024-02/info.csv")
PINDER_MIRROR = "https://pinderdata.org/2024-02/pdbs"


def materialize_pdb(path, content, lengths, synthetic=False):
    """Write a file atomically once Genie can parse its sequence and length."""
    if path.is_file():
        return True
    suffix = ".part.gz" if synthetic else ".part.pdb"
    temporary = path.with_name(path.name + suffix)
    try:
        temporary.write_bytes(content)
        structure = parse_pdb(str(temporary), synthetic=synthetic)
        if sorted(len(chain.residues) for chain in structure.chains) != sorted(lengths):
            return False
        if not all(res.gt_atom_mask[1] for chain in structure.chains for res in chain.residues):
            return False
        create_chain_ids(structure)
        temporary.replace(path)
        return True
    except (ValueError, IndexError, SystemExit):
        return False
    finally:
        temporary.unlink(missing_ok=True)


def prepare_afdb(archives, output, limit, max_length):
    index = pd.read_csv(AFDB_MANIFEST)
    eligible = index[index.seqLen.between(20, max_length) & (index.pLDDT >= 70)]
    eligible = eligible.set_index("name")
    pdbs = output / "pdbs"
    pdbs.mkdir(parents=True, exist_ok=True)
    selected = {}
    for archive_path in archives:
        with tarfile.open(archive_path, "r|*") as archive:
            for entry in archive:
                filename = Path(entry.name).name
                if not entry.isfile() or not filename.endswith(".pdb.gz"):
                    continue
                name = filename.removesuffix(".pdb.gz")
                if name not in eligible.index or name in selected:
                    continue
                row = eligible.loc[name]
                with archive.extractfile(entry) as stream:
                    if materialize_pdb(pdbs / filename, stream.read(), [row.seqLen], synthetic=True):
                        selected[name] = row
                if len(selected) >= limit:
                    break
        if len(selected) >= limit:
            break
    return index[index.name.isin(selected)]


def prepare_pinder(output, limit, max_length, seed, workers):
    index = pd.read_csv(PINDER_MANIFEST)
    chosen = index[
        (index.L_num_residues >= 20)
        & (index.R_num_residues >= 20)
        & (index.L_num_residues + index.R_num_residues <= max_length)
        & (index.L_num_interface_residues > 0)
        & (index.R_num_interface_residues > 0)
        & (index[["L_num_missing_ca", "L_num_missing_cb", "R_num_missing_ca", "R_num_missing_cb"]] == 0).all(axis=1)
    ].sample(frac=1, random_state=seed).drop_duplicates("cluster_id")
    pdbs = output / "filtered_pdbs"
    pdbs.mkdir(parents=True, exist_ok=True)

    def fetch(row):
        filename = f"{row.id}.pdb"
        path = pdbs / filename
        if path.is_file():
            return row.id
        with requests.Session() as session:
            retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
            session.mount("https://", HTTPAdapter(max_retries=retry))
            response = session.get(f"{PINDER_MIRROR}/{quote(filename)}", timeout=(10, 35))
            if response.status_code == 404:
                return None
            response.raise_for_status()
            if materialize_pdb(path, response.content, [row.L_num_residues, row.R_num_residues]):
                return row.id
        return None

    selected = set()
    rows = list(chosen.head(limit * 8).itertuples(index=False))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(rows), workers):
            for name in pool.map(fetch, rows[start:start + workers]):
                if name is not None:
                    selected.add(name)
            if len(selected) >= limit:
                break
    return index[index.id.isin(selected)].head(limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--afdb-archive", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("data/train/pdd_prepared"))
    parser.add_argument("--afdb-limit", type=int, default=16, help="Maximum matching structures to extract")
    parser.add_argument("--pinder-limit", type=int, default=128)
    parser.add_argument("--max-residues", type=int, default=192)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=20000)
    args = parser.parse_args()
    if min(args.afdb_limit, args.pinder_limit, args.workers, args.max_steps) < 1:
        parser.error("Limits, workers, and max-steps must be positive")
    if args.max_residues < 40:
        parser.error("max-residues must accommodate two chains of at least 20 residues")

    config = yaml.safe_load(Path("distillation.yaml").read_text(encoding="utf-8"))
    config["max_steps"] = args.max_steps
    config["checkpoint_every_n_step"] = min(args.max_steps, config["checkpoint_every_n_step"])
    datasets = config["data"]["dataset"]
    for dataset in datasets.values():
        dataset["max_n_res"] = args.max_residues
    for source in ("afdb", "pinder"):
        datasets[source]["datadir"] = str(args.output / source)

    pinder = prepare_pinder(args.output / "pinder", args.pinder_limit, args.max_residues, config["seed"], args.workers)
    afdb = prepare_afdb(args.afdb_archive, args.output / "afdb", args.afdb_limit, args.max_residues)
    for name, index, limit in (("afdb", afdb, args.afdb_limit), ("pinder", pinder, args.pinder_limit)):
        if index.empty:
            raise RuntimeError(f"{name}: no matching structures; check the source data and residue limit")
        index.to_csv(args.output / name / "info.csv", index=False)
        print(f"{name}: {len(index)} matched structures (requested up to {limit})")
    output_config = args.output / "distillation.yaml"
    output_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"Training configuration: {output_config}")


if __name__ == "__main__":
    main()
