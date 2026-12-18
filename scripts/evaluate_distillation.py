#!/usr/bin/env python
"""Generate benchmark samples with a distilled Genie student at a chosen NFE."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from lightning import Trainer, seed_everything

from genie3.generation.config.registry import build_sample_config_from_dict
from genie3.generation.data.data_module import GenieDataModule
from genie3.generation.distillation import ParallelHeadStudent
from genie3.generation.runner.runner import GenieRunner
from genie3.generation.diffusion.sampler.ddim import DDIMSampler


class VelocityEulerSampler(DDIMSampler):
    """Fuse velocity heads, then integrate once per requested NFE interval."""

    def sample(self, model, batch):
        if self.n_timestep % self.n_sample_step:
            raise ValueError("N must be divisible by NFE")
        n = self.n_timestep
        width = n // self.n_sample_step
        x = torch.randn_like(batch["gt_atom_positions"])
        mask = batch["gt_atom_mask"][..., None]
        for start in range(0, n, width):
            stop = start + width
            ddpm_t = n - start
            t = torch.full((x.shape[0],), ddpm_t / n, device=x.device)
            out = model.fused_velocity(batch, x, t, start, stop)
            x = (x + (width / n) * out["velocity"]) * mask
        result = {"xl": x}
        if self.predict_sequence:
            result["ai"] = self._sample_sequence(model, batch, x)
        return result


class DistilledRunner(GenieRunner):
    def setup(self, stage: str):
        if stage == "test":
            self.nfe = int(self.config.distillation_nfe)
            self.config.inference.sampler.sampler.n_sample_step = self.nfe
        super().setup(stage)
        if stage == "test":
            cfg = self.config.inference.sampler.sampler
            self.sampler = VelocityEulerSampler(
                n_sample_step=self.nfe,
                direction_scale=1.0,
                noise_scale=0.0,
                eta=0.0,
                verbose=cfg.verbose,
                predict_sequence=cfg.predict_sequence,
                predict_sidechain=cfg.predict_sidechain,
                sequence_decoding_order=getattr(cfg, "sequence_decoding_order", "all"),
            )
            self.sampler.set_n_timestep(self.diffusion.n_timestep)
            self.sampler.set_betas(self.diffusion.betas)

    def _load_checkpoint(self, filepath: str):
        checkpoint = torch.load(filepath, map_location="cpu", weights_only=False)
        n_heads = int(checkpoint["N"])
        if n_heads != self.diffusion.n_timestep:
            raise ValueError(
                f"Student has N={n_heads} heads but Genie config uses "
                f"n_timestep={self.diffusion.n_timestep}"
            )
        student = ParallelHeadStudent(
            self.model, n_heads, int(checkpoint["latent_dim"])
        )
        student.load_state_dict(checkpoint["student_state_dict"], strict=True)
        self.model = student


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Genie experiment YAML for one benchmark")
    parser.add_argument("--checkpoint", required=True, help="Saved student.pt")
    parser.add_argument("--nfe", required=True, type=int, help="Number of integration steps")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    n = int(checkpoint["N"])
    if not 1 <= args.nfe <= n or n % args.nfe:
        raise ValueError(f"NFE must be in [1, {n}] and divide N exactly")
    if "experiment" in raw:
        from genie3.config import load_experiment_config, to_generation_config

        run_config = load_experiment_config(str(config_path))
        generation = to_generation_config(run_config)
        generation["base"]["checkpoint"] = str(Path(args.checkpoint).resolve())
        generation["inference"]["sampler"]["sampler"]["n_sample_step"] = args.nfe
        # Keep each NFE run's PDBs and benchmark metrics in a separate directory.
        generation["io"]["outdir"] = str(
            Path(generation["io"]["outdir"]).with_name(
                Path(generation["io"]["outdir"]).name + f"-student-nfe{args.nfe}"
            )
        )
        config = build_sample_config_from_dict(generation)
    else:
        raw["base"]["checkpoint"] = str(Path(args.checkpoint).resolve())
        raw["inference"]["sampler"]["sampler"]["n_sample_step"] = args.nfe
        config = build_sample_config_from_dict(raw)
    if config.inference.sampler.name != "ddim":
        raise ValueError("Parallel-head velocity evaluation requires the DDIM schedule")
    config.distillation_nfe = args.nfe
    seed_everything(args.seed, workers=True)
    trainer = Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=args.devices if torch.cuda.is_available() else 1,
        deterministic=True,
        enable_progress_bar=True,
        inference_mode=False,
    )
    trainer.test(DistilledRunner(config), GenieDataModule(config.dataset))
    if "experiment" in raw:
        from genie3.evaluation.workflow import run_evaluation

        run_evaluation(
            config_path=str(config_path),
            input_dir=config.io.outdir,
            num_devices=args.devices,
        )


if __name__ == "__main__":
    main()
