"""Combine current training settings with paths prepared during setup."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("distillation.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/train/pdd_prepared/distillation.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/train/pdd_prepared/distillation.train.yaml"))
    args = parser.parse_args()

    source = yaml.safe_load(args.source.read_text(encoding="utf-8"))
    prepared = yaml.safe_load(args.prepared.read_text(encoding="utf-8"))
    if not isinstance(source, dict) or not isinstance(prepared, dict):
        parser.error("Both configuration files must contain YAML mappings")

    source_datasets = source["data"]["dataset"]
    prepared_datasets = prepared["data"]["dataset"]
    if source_datasets.keys() != prepared_datasets.keys():
        parser.error("Dataset names differ from prepared data; rerun setup after changing datasets")
    for name, dataset in source_datasets.items():
        dataset["datadir"] = prepared_datasets[name]["datadir"]
        dataset["max_n_res"] = prepared_datasets[name]["max_n_res"]

    token_limit = source["data"]["max_n_token"]
    for name, dataset in source_datasets.items():
        minimum_tokens = source["BATCH_SIZE"] * dataset["min_n_res"]
        if minimum_tokens > token_limit:
            parser.error(
                f"BATCH_SIZE={source['BATCH_SIZE']} requires at least {minimum_tokens} "
                f"tokens for {name}, but max_n_token={token_limit}; lower BATCH_SIZE "
                "or raise data.max_n_token"
            )

    # Training settings come from the root config, even when setup ran earlier.
    # An explicit environment override keeps short smoke runs convenient.
    if "PDD_MAX_STEPS" in os.environ:
        try:
            source["max_steps"] = int(os.environ["PDD_MAX_STEPS"])
        except ValueError:
            parser.error("PDD_MAX_STEPS must be a positive integer")
        if source["max_steps"] < 1:
            parser.error("PDD_MAX_STEPS must be a positive integer")
    source["checkpoint_every_n_step"] = min(
        source["checkpoint_every_n_step"], source["max_steps"]
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(source, sort_keys=False), encoding="utf-8")
    print(f"Training configuration: {args.output}")
    print(f"LR={source['LR']} BATCH_SIZE={source['BATCH_SIZE']} max_steps={source['max_steps']}")


if __name__ == "__main__":
    main()
