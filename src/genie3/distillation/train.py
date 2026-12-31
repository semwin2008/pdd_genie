"""Single-GPU distillation using Genie's own training feature pipeline."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path

import torch
import yaml

from genie3.distillation.core import ParallelStudent, distillation_loss, validate_schedule
from genie3.generation.config.registry import get_config
from genie3.generation.data.data_module import GenieDataModule
from genie3.generation.diffusion.schedule import get_betas
from genie3.generation.model.registry import get_model
from genie3.generation.utils.feat_utils import prepare_tensor_features


def load_teacher(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    weights = OrderedDict()
    for key, value in state.items():
        key = key.replace("_orig_mod.", "").replace(
            ".linear_motif_template.", ".linear_cond_template.")
        if key.startswith("model."):
            weights[key[len("model."):]] = value
    model.load_state_dict(weights, strict=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Distil Genie with parallel decoding")
    parser.add_argument("--config", default="distillation.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    spec = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    model_spec, train_spec = spec["model"], spec["training"]
    n, l_min, l_max, nfe = (int(model_spec[key]) for key in
                              ("N", "L_min", "L_max", "NFE"))
    validate_schedule(n, l_min, l_max, nfe)
    substeps = int(train_spec.get("teacher_substeps", 1))
    if substeps < 1:
        raise ValueError("teacher_substeps must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("Distillation requires a CUDA GPU")
    device = torch.device("cuda")
    torch.manual_seed(int(train_spec.get("seed", 100)))

    genie_config = get_config(spec["teacher"]["config"])
    teacher = get_model(genie_config.model)
    load_teacher(teacher, spec["teacher"]["checkpoint"])
    teacher.to(device).eval().requires_grad_(False)
    backbone = get_model(genie_config.model)
    backbone.load_state_dict(teacher.state_dict())
    diffusion_cfg = genie_config.diffusion.diffusion
    betas = get_betas(diffusion_cfg.n_timestep, diffusion_cfg.schedule)
    alphas = torch.cumprod(1 - betas, dim=0)
    student = ParallelStudent(backbone, l_max, alphas)
    student.n_grid = n
    student.to(device).train()
    optimizer = torch.optim.Adam(student.parameters(), lr=float(train_spec.get("lr", 1e-5)))
    checkpoint_path = Path(train_spec.get("checkpoint", "runs/distillation/student.pt"))
    start_step = 0
    if args.resume:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if saved["n_grid"] != n or saved["l_max"] != l_max:
            raise ValueError("Resume checkpoint schedule does not match configuration")
        student.load_state_dict(saved["student"])
        optimizer.load_state_dict(saved["optimizer"])
        start_step = int(saved["step"])
    data = GenieDataModule(genie_config.data)
    data.setup("fit")
    iterator = iter(data.train_dataloader())
    max_steps = int(train_spec["max_steps"])
    save_every = int(train_spec.get("save_every", 1000))
    if max_steps < 1 or save_every < 1:
        raise ValueError("max_steps and save_every must be positive")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    for step in range(start_step + 1, max_steps + 1):
        raw = next(iterator)
        batch = prepare_tensor_features(raw[1], device=device, reduce_dim=0)
        optimizer.zero_grad(set_to_none=True)
        loss = distillation_loss(student, teacher, batch, n, l_min, l_max, substeps)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), float(train_spec.get("grad_clip", 1.0)))
        optimizer.step()
        if step % int(train_spec.get("log_every", 100)) == 0:
            print(f"step={step} loss={loss.item():.6f}", flush=True)
        if step % save_every == 0 or step == max_steps:
            payload = {"student": student.state_dict(), "optimizer": optimizer.state_dict(),
                       "step": step, "n_grid": n, "l_max": l_max,
                       "teacher_config": spec["teacher"]["config"]}
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save(payload, temporary)
            temporary.replace(checkpoint_path)


if __name__ == "__main__":
    main()
