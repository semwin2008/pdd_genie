"""Save the initialized PDD student without taking an optimizer step."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from genie3.generation.distillation import build_student, build_teacher, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    teacher, model_config = build_teacher(config)
    student = build_student(teacher, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "pdd_format": 1,
        "pdd_config": config,
        "model_config": model_config.model.to_dict(),
        "prot_rep_mode": model_config.common.prot_rep_mode,
        "n_timestep": model_config.diffusion.diffusion.n_timestep,
        "state_dict": {"student." + key: value for key, value in student.state_dict().items()},
    }, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
