"""Parallel velocity heads and DDPM/DDIM teacher conversion for Genie."""

from __future__ import annotations

import torch
from torch import nn
from genie3.generation.utils.affine_utils import rot_vec_mul


class ParallelHeadStudent(nn.Module):
    """A Genie denoiser followed by N independently trainable output heads."""

    def __init__(self, backbone: nn.Module, n_heads: int, latent_dim: int):
        super().__init__()
        if n_heads < 1:
            raise ValueError("n_heads must be at least 1")
        self.backbone = backbone
        self.n_heads = int(n_heads)
        # Each head maps the Genie transformer single representation to a local
        # 3D velocity. The noisy structure frame rotates it into global space.
        self.heads = nn.ModuleList(nn.Linear(latent_dim, 3) for _ in range(n_heads))
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, batch, xl, t):
        base = self.backbone(batch=batch, xl=xl, t=t, return_latent=True)
        local = torch.stack([head(base["latent_si"]) for head in self.heads], dim=0)
        rotations = base["frame_rots"].unsqueeze(0).expand(self.n_heads, *base["frame_rots"].shape)
        velocities = rot_vec_mul(rotations, local)
        velocities = velocities * batch["gt_atom_mask"][None, ..., None]
        return {**base, "velocity_heads": velocities}

    def velocity_at(self, batch, xl, t, head_index: int):
        out = self.backbone(batch=batch, xl=xl, t=t, return_latent=True)
        local = self.heads[head_index](out["latent_si"])
        velocity = rot_vec_mul(out["frame_rots"], local)
        return velocity * batch["gt_atom_mask"][..., None]

    def fused_velocity(self, batch, xl, t, start: int, stop: int):
        """Run the shared backbone once and average velocities in one interval."""
        if not 0 <= start < stop <= self.n_heads:
            raise ValueError(f"Invalid head interval [{start}, {stop})")
        out = self.backbone(batch=batch, xl=xl, t=t, return_latent=True)
        local = torch.stack(
            [self.heads[i](out["latent_si"]) for i in range(start, stop)], dim=0
        )
        rotations = out["frame_rots"].unsqueeze(0).expand(stop - start, *out["frame_rots"].shape)
        out["velocity"] = rot_vec_mul(rotations, local).mean(dim=0)
        out["velocity"] = out["velocity"] * batch["gt_atom_mask"][..., None]
        return out


def genie_ddim_transition(x_t, x_0, alpha_bar_t, alpha_bar_s, mask):
    """One deterministic unit step matching Genie ``DDIMSampler._step``."""
    residual = (x_t - x_0) * mask.unsqueeze(-1)
    alpha_t = alpha_bar_t.view(-1, 1, 1)
    alpha_s = alpha_bar_s.view(-1, 1, 1)
    x0_reconstructed = (
        x_t - (1.0 - alpha_t).clamp_min(0).sqrt() * residual
    ) / alpha_t.clamp_min(1e-8).sqrt()
    next_x = alpha_s.sqrt() * x0_reconstructed
    next_x = next_x + (1.0 - alpha_s).clamp_min(0).sqrt() * residual
    return next_x * mask.unsqueeze(-1)


def teacher_velocity(teacher, batch, x_t, ddpm_t, alpha_bar, n_timestep):
    """Convert Genie teacher's DDPM denoiser into a forward-time secant velocity.

    Flow time runs from high-noise DDPM timestep N toward clean timestep 0.
    The target is the teacher's deterministic DDIM displacement divided by Δt.
    """
    time = ddpm_t.float() / n_timestep
    x0 = teacher(batch=batch, xl=x_t, t=time)["xl"]
    next_index = (ddpm_t - 1).clamp_min(0)
    x_next = genie_ddim_transition(
        x_t, x0, alpha_bar[ddpm_t], alpha_bar[next_index], batch["gt_atom_mask"]
    )
    return (x_next - x_t) * n_timestep


def extract_genie_model_state(checkpoint):
    """Extract a Genie model state dict from Lightning or raw checkpoints."""
    state = checkpoint.get("state_dict", checkpoint)
    prefixes = ("model.", "_orig_mod.")
    result = {}
    for key, value in state.items():
        clean = key
        if clean.startswith("model."):
            clean = clean[len("model."):]
        if clean.startswith("_orig_mod."):
            clean = clean[len("_orig_mod."):]
        result[clean] = value
    return result
