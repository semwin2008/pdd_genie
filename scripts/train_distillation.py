"""Train an unfused PDD student on the original Genie data pipelines."""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="distillation.yaml")
    parser.add_argument("--resume", help="Lightning PDD checkpoint, including optimizer/data state")
    parser.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args()

    import copy
    import random
    import numpy as np
    import torch
    from lightning import LightningModule, Trainer, seed_everything
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
    from ml_collections import ConfigDict
    from genie3.generation.config.data.registry import get_data_config
    from genie3.generation.data.data_module import GenieDataModule
    from genie3.generation.distillation import (
        build_student, build_teacher, load_config, parallel_decoding_loss,
    )
    from genie3.generation.utils.feat_utils import prepare_tensor_features

    config = load_config(args.config)
    seed_everything(config["seed"], workers=True)
    teacher, genie_config = build_teacher(config)
    data = get_data_config(ConfigDict(config["data"]))
    data.update(ConfigDict(config["data"]))
    for generator in data.dataset.values():
        generator.batch_size = config["BATCH_SIZE"]
        datadir = Path(generator.datadir)
        if not (datadir / "info.csv").is_file():
            raise FileNotFoundError(f"Missing {datadir / 'info.csv'}; download the dataset manifest")
        structure_paths = {
            "afdb": ("pdbs", "*.pdb.gz"),
            "pinder": ("filtered_pdbs", "*.pdb"),
        }
        if generator.source in structure_paths:
            directory, pattern = structure_paths[generator.source]
            if next((datadir / directory).glob(pattern), None) is None:
                raise FileNotFoundError(
                    f"Missing {datadir / directory / pattern}. Hugging Face hosts the manifest "
                    "only. Provide the matching structures or run the smoke test in distillation.md."
                )
    for pipeline in data.pipeline.values():
        pipeline.prot_rep_mode = genie_config.common.prot_rep_mode
    # Padded batches legitimately have gt_atom_mask=0, even with complete PDBs.
    data.drop_if_missing_atom = False

    class DistillationRunner(LightningModule):
        def __init__(self):
            super().__init__()
            self.student = build_student(teacher, config)
            if not config.get("train_backbone", True):
                self.student.backbone.requires_grad_(False)
            # Keep frozen teacher out of student/optimizer checkpoints.
            self._teacher_holder = [teacher]
            self._resume_rng = None

        def on_fit_start(self):
            teacher.to(self.device).eval()
            if self._resume_rng is not None:
                state = self._resume_rng
                torch.set_rng_state(state["torch"].cpu())
                np.random.set_state(state["numpy"])
                random.setstate(state["python"])
                if self.device.type == "cuda" and state["cuda"] is not None:
                    torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda"]])

        def training_step(self, batch, batch_idx):
            # Distillation uses deterministic teacher/student fields; gradients
            # remain enabled for the student's backbone despite eval-mode dropout.
            self.student.eval()
            features = prepare_tensor_features(batch[1], reduce_dim=0)
            loss = parallel_decoding_loss(self.student, teacher, features)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PDD loss")
            self.log("train/pdd_loss", loss, on_step=True, batch_size=config["BATCH_SIZE"], prog_bar=True)
            return loss

        def configure_optimizers(self):
            return torch.optim.Adam(
                (p for p in self.student.parameters() if p.requires_grad), lr=config["LR"]
            )

        def on_save_checkpoint(self, checkpoint):
            checkpoint.update({
                "pdd_format": 1,
                "pdd_config": copy.deepcopy(config),
                "model_config": genie_config.model.to_dict(),
                "prot_rep_mode": genie_config.common.prot_rep_mode,
                "n_timestep": genie_config.diffusion.diffusion.n_timestep,
                "pdd_rng": {
                    "torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                    "python": random.getstate(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
            })

        def on_load_checkpoint(self, checkpoint):
            if checkpoint.get("pdd_format") != 1 or checkpoint["pdd_config"] != config:
                raise ValueError("Resume requires an unfused PDD checkpoint with the same configuration")
            self._resume_rng = checkpoint.get("pdd_rng")

    outdir = Path(config["outdir"])
    outdir.mkdir(parents=True, exist_ok=True)
    runner = DistillationRunner()
    trainer = Trainer(
        accelerator=args.accelerator, devices=1, max_steps=config["max_steps"],
        deterministic=True, num_sanity_val_steps=0,
        accumulate_grad_batches=config.get("accumulate_grad_batches", 1),
        gradient_clip_val=config.get("gradient_clip_val", 1.0),
        log_every_n_steps=1,
        logger=[
            CSVLogger(str(outdir), name="logs"),
            TensorBoardLogger(str(outdir), name="tensorboard", flush_secs=5),
        ],
        callbacks=[ModelCheckpoint(
            dirpath=str(outdir / "checkpoints"), filename="step={step}",
            auto_insert_metric_name=False, save_top_k=-1, save_last=True,
            every_n_train_steps=config["checkpoint_every_n_step"],
        )],
    )
    trainer.fit(runner, GenieDataModule(data), ckpt_path=args.resume, weights_only=False)
    # Always retain all N heads. Fusion happens only in sample(..., NFE).
    trainer.save_checkpoint(str(outdir / "student.ckpt"))


if __name__ == "__main__":
    main()
