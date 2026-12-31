"""Change of variables from Genie diffusion to a deterministic flow field.

Progress time u runs from noise (0) to structure (1), opposite to Genie's
diffusion time. Genie predicts noise; its VP schedule defines a deterministic
velocity field. An identity linear head makes the teacher/student head copy
explicit without changing the pretrained function.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


def validate_schedule(n: int, l_min: int, l_max: int, nfe: int) -> None:
    if min(n, l_min, l_max, nfe) < 1 or l_min > l_max or n % l_min or n % nfe:
        raise ValueError("Require positive N, L_min <= L_max, N % L_min == 0 and N % NFE == 0")
    if l_max > n or n // nfe > l_max:
        raise ValueError("Require L_max <= N and N/NFE <= L_max")


def load_genie_backbone(model: nn.Module, checkpoint_path: str) -> None:
    """Load Genie's Lightning checkpoint into a bare denoiser."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    weights = OrderedDict()
    for key, value in checkpoint["state_dict"].items():
        key = key.replace("_orig_mod.", "").replace(
            ".linear_motif_template.", ".linear_cond_template.")
        if key.startswith("model."):
            weights[key[len("model."):]] = value
    model.load_state_dict(weights, strict=True)


def _ddim_velocity(prediction, alphas, x, index, n_grid, width=1.0):
    """Finite difference of Genie's deterministic DDIM trajectory."""
    total = alphas.numel() - 1
    step = max(1, round((1 - index / n_grid) * total))
    next_step = max(0, round((1 - (index + width) / n_grid) * total))
    alpha, next_alpha = alphas[step], alphas[next_step]
    noise = x - prediction
    x0 = (x - (1 - alpha).sqrt() * noise) / alpha.sqrt()
    next_x = next_alpha.sqrt() * x0 + (1 - next_alpha).sqrt() * noise
    return (next_x - x) * (n_grid / width)


class ParallelStudent(nn.Module):
    def __init__(self, backbone: nn.Module, n_heads: int, alphas_cumprod: torch.Tensor,
                 teacher_head: nn.Linear | None = None):
        super().__init__()
        self.backbone = backbone
        self.heads = nn.ModuleList(nn.Linear(3, 3) for _ in range(n_heads))
        for head in self.heads:
            if teacher_head is None:
                nn.init.eye_(head.weight)
                nn.init.zeros_(head.bias)
            else:
                head.load_state_dict(teacher_head.state_dict())
        self.register_buffer("alphas_cumprod", alphas_cumprod.clone())

    def base_velocity(self, batch: dict, x: torch.Tensor, index: int):
        """Convert Genie's predicted noise displacement to a cleanward velocity."""
        total = self.alphas_cumprod.numel() - 1
        step = max(1, round((1 - index / self.n_grid) * total))
        t = x.new_full((x.shape[0],), step / total)
        prediction = self.backbone(batch=batch, xl=x, t=t)
        velocity = _ddim_velocity(prediction["xl"], self.alphas_cumprod,
                                  x, index, self.n_grid)
        return velocity * batch["gt_atom_mask"].unsqueeze(-1), prediction.get("ai")

    def velocities(self, batch: dict, x: torch.Tensor, index: int):
        velocity, sequence = self.base_velocity(batch, x, index)
        return torch.stack([head(velocity) for head in self.heads], dim=0), sequence

    def fused_velocity(self, batch: dict, x: torch.Tensor, index: int, count: int):
        """One backbone pass and one algebraically fused linear head."""
        velocity, _ = self.base_velocity(batch, x, index)
        weights = torch.stack([h.weight for h in self.heads[:count]]).mean(0)
        biases = torch.stack([h.bias for h in self.heads[:count]]).mean(0)
        return F.linear(velocity, weights, biases) * batch["gt_atom_mask"].unsqueeze(-1)

    def forward(self, batch: dict, xl: torch.Tensor, t: torch.Tensor):
        """Expose Genie's sequence logits to its existing sequence decoder."""
        return self.backbone(batch=batch, xl=xl, t=t)


class FlowTeacher(nn.Module):
    """Pretrained Genie backbone expressed as a flow velocity model."""

    def __init__(self, backbone: nn.Module, alphas_cumprod: torch.Tensor, n_grid: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(3, 3)
        nn.init.eye_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("alphas_cumprod", alphas_cumprod.clone())
        self.n_grid = n_grid

    def velocity(self, batch: dict, x: torch.Tensor, index: float):
        raw = teacher_velocity(self.backbone, self.alphas_cumprod,
                               batch, x, index, self.n_grid)
        return self.head(raw) * batch["gt_atom_mask"].unsqueeze(-1)

    def forward(self, batch: dict, xl: torch.Tensor, t: torch.Tensor):
        return self.backbone(batch=batch, xl=xl, t=t)


@torch.no_grad()
def teacher_velocity(teacher, alphas_cumprod, batch, x, index: float,
                     n_grid: int, width: float = 1.0):
    total = alphas_cumprod.numel() - 1
    step = max(1, round((1 - index / n_grid) * total))
    t = x.new_full((x.shape[0],), step / total)
    prediction = teacher(batch=batch, xl=x, t=t)["xl"]
    return (_ddim_velocity(prediction, alphas_cumprod, x, index, n_grid, width)
            * batch["gt_atom_mask"].unsqueeze(-1))


def distillation_loss(student, teacher, batch: dict, n_grid: int, l_min: int,
                      l_max: int, teacher_substeps: int = 1):
    """Sample a grid start and head, roll out student, then match teacher slope."""
    device = batch["gt_atom_positions"].device
    starts = torch.arange(0, n_grid - l_max + 1, l_min, device=device)
    n = int(starts[torch.randint(len(starts), (1,), device=device)].item())
    k = int(torch.randint(l_max, (1,), device=device).item())
    x0 = batch["gt_atom_positions"]
    mask = batch["gt_atom_mask"].unsqueeze(-1)
    total = student.alphas_cumprod.numel() - 1
    step = max(1, round((1 - n / n_grid) * total))
    alpha = student.alphas_cumprod[step]
    x = (alpha.sqrt() * x0 + (1 - alpha).sqrt() * torch.randn_like(x0)) * mask
    predicted, _ = student.velocities(batch, x, n)
    # The target trajectory is detached: gradients flow only through head k.
    with torch.no_grad():
        xk = x.detach()
        for i in range(k):
            xk = (xk + predicted[i].detach() / n_grid) * mask
        target_state = xk
        for sub in range(teacher_substeps):
            u_index = n + k + sub / teacher_substeps
            speed = teacher.velocity(batch, target_state, u_index)
            target_state = (target_state + speed / (n_grid * teacher_substeps)) * mask
        target = (target_state - xk) * n_grid
    squared = ((predicted[k] - target) * mask).square()
    return squared.sum() / (mask.sum() * x.shape[-1]).clamp_min(1)
