"""Parallel-head distillation helpers for Genie DDPM denoisers.

Genie's native model predicts clean coordinates (``xl``), not a flow velocity.
The student therefore keeps the Genie denoiser as its shared backbone and adds
parallel coordinate heads.  Each head is initialized to the identity map and
predicts the clean structure at one point on the DDIM trajectory.
"""

from __future__ import annotations

import torch
from torch import nn


class ParallelHeadStudent(nn.Module):
    """A Genie denoiser followed by N independently trainable output heads."""

    def __init__(self, backbone: nn.Module, n_heads: int):
        super().__init__()
        if n_heads < 1:
            raise ValueError("n_heads must be at least 1")
        self.backbone = backbone
        self.n_heads = int(n_heads)
        self.inference_nfe: int | None = None
        self.heads = nn.ModuleList(nn.Linear(3, 3) for _ in range(n_heads))
        for head in self.heads:
            nn.init.eye_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, batch, xl, t):
        if self.inference_nfe is not None:
            n_timestep = self.n_heads
            if n_timestep % self.inference_nfe:
                raise ValueError("N must be divisible by NFE for fused inference")
            step = n_timestep // self.inference_nfe
            timestep = int(round(float(t[0].detach().item()) * n_timestep))
            stop = max(1, min(timestep, n_timestep))
            start = max(0, stop - step)
            return self.fused_output(batch, xl, t, start, stop)
        base = self.backbone(batch=batch, xl=xl, t=t)
        coordinates = base["xl"]
        outputs = torch.stack([head(coordinates) for head in self.heads], dim=0)
        return {**base, "xl_heads": outputs, "xl": outputs[0]}

    def fused_output(self, batch, xl, t, start: int, stop: int):
        """Apply a timestep weighted fused head over the half-open interval."""
        if not 0 <= start < stop <= self.n_heads:
            raise ValueError(f"Invalid head interval [{start}, {stop})")
        out = self.backbone(batch=batch, xl=xl, t=t)
        # The configured training schedule is uniform; this is its Δt weighted mean.
        out["xl"] = torch.stack(
            [self.heads[i](out["xl"]) for i in range(start, stop)], dim=0
        ).mean(dim=0)
        return out


def ddpm_clean_to_noise(x_t, x_0, alpha_bar_t, mask):
    """Return the residual used by Genie DDIM (``x_t - model_output``)."""
    del alpha_bar_t
    return (x_t - x_0) * mask.unsqueeze(-1)


def ddim_transition(x_t, x_0, alpha_bar_t, alpha_bar_s, mask):
    """Match Genie ``DDIMSampler._step`` with eta=0 and step direction 1."""
    residual = ddpm_clean_to_noise(x_t, x_0, alpha_bar_t, mask)
    alpha_t = alpha_bar_t.view(-1, 1, 1)
    alpha_s = alpha_bar_s.view(-1, 1, 1)
    x0_reconstructed = (
        x_t - (1.0 - alpha_t).clamp_min(0).sqrt() * residual
    ) / alpha_t.clamp_min(1e-8).sqrt()
    next_x = alpha_s.sqrt() * x0_reconstructed
    next_x = next_x + (1.0 - alpha_s).clamp_min(0).sqrt() * residual
    return next_x * mask.unsqueeze(-1)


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
