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
    ddim_transition,
    extract_genie_model_state,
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
    student = ParallelHeadStudent(copy.deepcopy(teacher), n).to(device)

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

    for step, raw in enumerate(batches, start=1):
        if step > steps:
            break
        batch = prepare_tensor_features(raw[1], device=device, reduce_dim=0)
        mask = batch["gt_atom_mask"]
        clean = batch["gt_atom_positions"]
        bsz = clean.shape[0]

        # Genie indexes noise from 1 (clean endpoint) through N (most noise).
        n_idx = torch.randint(0, n // l_min, (bsz,), device=device) * l_min
        t_n = n_idx + 1
        noise = torch.randn_like(clean) * mask[..., None]
        x_n = (alpha_bar[t_n, None, None].sqrt() * clean
               + (1 - alpha_bar[t_n, None, None]).sqrt() * noise) * mask[..., None]
        k_idx = torch.stack([
            torch.randint(max(0, int(i) - l_max + 1), int(i) + 1, (), device=device)
            for i in n_idx
        ])

        # Follow the student DDIM trajectory without gradient to the selected k.
        with torch.no_grad():
            x_k_rows = []
            for idx in range(bsz):
                one = {key: (value[idx:idx + 1] if isinstance(value, torch.Tensor)
                             and value.ndim > 0 and value.shape[0] == bsz else value)
                       for key, value in batch.items()}
                x = x_n[idx:idx + 1]
                n_i, k_i = int(n_idx[idx]), int(k_idx[idx])
                for offset in range(n_i, k_i, -1):
                    time = torch.full((1,), (offset + 1) / n, device=device)
                    pred = student.heads[offset](
                        student.backbone(batch=one, xl=x, t=time)["xl"]
                    )
                    x = ddim_transition(
                        x, pred, alpha_bar[offset + 1:offset + 2],
                        alpha_bar[offset:offset + 1], one["gt_atom_mask"],
                    )
                x_k_rows.append(x)
            x_k = torch.cat(x_k_rows, dim=0)
        t_k = k_idx + 1
        time_k = t_k.float() / n
        pred_student = student(batch=batch, xl=x_k, t=time_k)["xl_heads"]
        target = torch.empty_like(clean)
        with torch.no_grad():
            # Teacher evaluates the same noisy state at the destination timestep.
            for idx in range(bsz):
                one = {key: (value[idx:idx + 1] if isinstance(value, torch.Tensor)
                             and value.ndim > 0 and value.shape[0] == bsz else value)
                       for key, value in batch.items()}
                target[idx] = teacher(
                    batch=one, xl=x_k[idx:idx + 1], t=time_k[idx:idx + 1]
                )["xl"][0]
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
                        "genie_config": str(Path(cfg["genie_config"]).resolve()),
                        "teacher_checkpoint": str(Path(cfg["teacher_checkpoint"]).resolve()),
                        "step": step}, output / f"student-step-{step}.pt")

    torch.save({"student_state_dict": student.state_dict(), "N": n,
                "genie_config": str(Path(cfg["genie_config"]).resolve()),
                "teacher_checkpoint": str(Path(cfg["teacher_checkpoint"]).resolve()),
                "step": min(steps, step)}, output / "student.pt")
    print(f"Saved {output / 'student.pt'}", flush=True)


if __name__ == "__main__":
    main()
