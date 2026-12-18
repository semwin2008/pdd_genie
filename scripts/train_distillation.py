#!/usr/bin/env python
"""Train parallel-head Genie distillation from a Genie training configuration."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
import yaml
from torch.optim import AdamW

from genie3.generation.config.registry import get_config
from genie3.generation.data.data_module import GenieDataModule
from genie3.generation.distillation import (
    ParallelHeadStudent,
    extract_genie_model_state,
    teacher_velocity,
)
from genie3.generation.model.registry import get_model
from genie3.generation.diffusion.schedule import get_betas
from genie3.generation.utils.feat_utils import prepare_tensor_features


def load_yaml(path):
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="distillation.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    n = int(cfg["N"])
    l_min, l_max = int(cfg["L_min"]), int(cfg["L_max"])
    if n <= 0 or l_min < 1 or l_max < 1 or n % l_min or not 1 <= l_min <= l_max <= n:
        raise ValueError("Require N > 0, N divisible by L_min, and 1 <= L_min <= L_max <= N")
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    genie = get_config(cfg["genie_config"])
    if n != int(genie.diffusion.diffusion.n_timestep):
        raise ValueError(
            f"N={n} must equal Genie diffusion n_timestep="
            f"{genie.diffusion.diffusion.n_timestep}"
        )
    for generator in genie.data.dataset.values():
        generator.batch_size = int(cfg["BATCH_SIZE"])
    teacher = get_model(genie.model).to(device)
    checkpoint = torch.load(cfg["teacher_checkpoint"], map_location="cpu", weights_only=False)
    teacher.load_state_dict(extract_genie_model_state(checkpoint), strict=True)
    teacher.eval().requires_grad_(False)
    latent_dim = int(genie.model.model.single_feature_net.c_s)
    student = ParallelHeadStudent(copy.deepcopy(teacher), n, latent_dim).to(device)

    dm = GenieDataModule(genie.data)
    dm.setup("fit")
    batches = dm.train_dataloader()
    alpha_bar = torch.cumprod(
        1.0 - get_betas(n, genie.diffusion.diffusion.schedule), dim=0
    ).to(device)
    optimizer = AdamW(student.parameters(), lr=float(cfg["LR"]))
    output = Path(cfg.get("output_dir", "runs/distillation"))
    output.mkdir(parents=True, exist_ok=True)
    steps = int(cfg.get("steps", 10000))
    student.train()

    batch_iterator = iter(batches)
    for step in range(1, steps + 1):
        raw = next(batch_iterator)
        batch = prepare_tensor_features(raw[1], device=device, reduce_dim=0)
        mask = batch["gt_atom_mask"]
        clean = batch["gt_atom_positions"]
        bsz = clean.shape[0]

        # Flow index 0 is the noisiest state (DDPM N); flow index N is clean.
        n_idx = torch.randint(0, n // l_min, (bsz,), device=device) * l_min
        t_n = n - n_idx
        noise = torch.randn_like(clean) * mask[..., None]
        x_n = (alpha_bar[t_n, None, None].sqrt() * clean
               + (1 - alpha_bar[t_n, None, None]).sqrt() * noise) * mask[..., None]
        k_idx = torch.stack([
            torch.randint(int(i), min(n - 1, int(i) + l_max - 1) + 1, (), device=device)
            for i in n_idx
        ])

        # Euler-integrate student velocity heads to k without gradient.
        with torch.no_grad():
            x_k_rows = []
            for idx in range(bsz):
                one = {key: (value[idx:idx + 1] if isinstance(value, torch.Tensor)
                             and value.ndim > 0 and value.shape[0] == bsz else value)
                       for key, value in batch.items()}
                x = x_n[idx:idx + 1]
                n_i, k_i = int(n_idx[idx]), int(k_idx[idx])
                for flow_step in range(n_i, k_i):
                    ddpm_t = n - flow_step
                    time = torch.full((1,), ddpm_t / n, device=device)
                    velocity = student.velocity_at(one, x, time, flow_step)
                    x = (x + velocity / n) * one["gt_atom_mask"][..., None]
                x_k_rows.append(x)
            x_k = torch.cat(x_k_rows, dim=0)
        ddpm_k = n - k_idx
        time_k = ddpm_k.float() / n
        pred_student = student(batch=batch, xl=x_k, t=time_k)["velocity_heads"]
        with torch.no_grad():
            target = teacher_velocity(teacher, batch, x_k, ddpm_k, alpha_bar, n)
        selected = pred_student[k_idx, torch.arange(bsz, device=device)]
        loss = (((selected - target) ** 2) * mask[..., None]).sum()
        loss = loss / (mask.sum().clamp_min(1) * clean.shape[-1])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), float(cfg.get("grad_clip", 1.0)))
        optimizer.step()

        if step % int(cfg.get("log_every", 20)) == 0 or step == 1:
            print(f"step={step}/{steps} loss={loss.item():.6f}", flush=True)
        if step % int(cfg.get("save_every", 1000)) == 0:
            torch.save({"student_state_dict": student.state_dict(), "N": n,
                        "latent_dim": latent_dim,
                        "genie_config": str(Path(cfg["genie_config"]).resolve()),
                        "teacher_checkpoint": str(Path(cfg["teacher_checkpoint"]).resolve()),
                        "step": step}, output / f"student-step-{step}.pt")

    torch.save({"student_state_dict": student.state_dict(), "N": n,
                "latent_dim": latent_dim,
                "genie_config": str(Path(cfg["genie_config"]).resolve()),
                "teacher_checkpoint": str(Path(cfg["teacher_checkpoint"]).resolve()),
                "step": min(steps, step)}, output / "student.pt")
    print(f"Saved {output / 'student.pt'}", flush=True)


if __name__ == "__main__":
    main()
