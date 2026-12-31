"""Parallel decoding distillation using Genie's final local translation head.

Time u runs from noise (0) to data (1); Genie time runs in reverse.
This module keeps its numerical core independent of Lightning.
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn


def validate_config(config):
    for key in ("N", "L_min", "L_max", "BATCH_SIZE", "teacher_substeps", "max_steps"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    n = config["N"]
    if not 1 <= config["L_min"] <= config["L_max"] <= n:
        raise ValueError("Require 1 <= L_min <= L_max <= N")
    if n % config["L_min"]:
        raise ValueError("N must be divisible by L_min")
    if not math.isfinite(config["LR"]) or config["LR"] <= 0:
        raise ValueError("LR must be finite and positive")
    if type(config.get("train_backbone", True)) is not bool:
        raise ValueError("train_backbone must be a boolean")
    grid = torch.as_tensor(config.get("time_grid", torch.linspace(0, 1, n + 1)))
    if grid.shape != (n + 1,) or not torch.isfinite(grid).all():
        raise ValueError("time_grid must contain N+1 finite values")
    if grid[0] != 0 or grid[-1] != 1 or not (grid.diff() > 0).all():
        raise ValueError("time_grid must increase strictly from 0 to 1")
    block_length(config, config["NFE"])
    return config


def block_length(config, nfe):
    n = config["N"]
    if type(nfe) is not int or nfe < 1 or n % nfe:
        raise ValueError("NFE must be a positive divisor of N")
    length = n // nfe
    if length % config["L_min"] or not config["L_min"] <= length <= config["L_max"]:
        raise ValueError("N/NFE must be a multiple of L_min and at most L_max")
    return length


def load_config(path):
    import yaml
    with open(path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    return validate_config(config)


def cosine_coefficients(u, n_timestep):
    """Continuous extension of Genie's cosine schedule, including endpoints.

    alpha=cos(theta), sigma=sin(theta), theta=(1-u)*T*pi/(2*(T+1)).
    Returns alpha, sigma, A=alpha'/alpha, B=sigma'-A*sigma.
    Thus dx/du=A*x+B*eps for Genie's eps=x-model['xl'].
    """
    omega = math.pi * n_timestep / (2 * (n_timestep + 1))
    theta = (1 - u.double()) * omega
    alpha, sigma = theta.cos(), theta.sin()
    return tuple(x.to(u.dtype) for x in (alpha, sigma, omega * sigma / alpha, -omega / alpha))


def rotate(rotation, vectors):
    return torch.matmul(rotation, vectors.unsqueeze(-1)).squeeze(-1)


class GenieVelocityBackbone(nn.Module):
    """Genie up to its last affine translation, plus analytic ODE features.

    In the last local frame, eps=R^T(x-p)-W*s-b. The augmented latent
    [B*s, B*R^T(x-p), A*R^T*x, B] makes the velocity head exactly linear:
    H=[-W, I, I, -b]. No new randomly initialized teacher is introduced.
    """

    def __init__(self, denoiser, n_timestep):
        super().__init__()
        self.denoiser = denoiser
        self.n_timestep = n_timestep
        final = denoiser.structure_net.net[-1].bb_update.linear
        self.feature_dim = final.in_features + 7
        # These parameters are replaced by H and have no path to the loss.
        final.requires_grad_(False)
        if hasattr(denoiser, "sequence_net"):
            denoiser.sequence_net.requires_grad_(False)

    def initial_head(self):
        final = self.denoiser.structure_net.net[-1].bb_update.linear
        head = nn.Linear(self.feature_dim, 3, bias=False).to(final.weight)
        with torch.no_grad():
            head.weight.zero_()
            c = final.in_features
            head.weight[:, :c].copy_(-final.weight[3:])
            head.weight[:, c:c + 3].copy_(torch.eye(3, device=final.weight.device))
            head.weight[:, c + 3:c + 6].copy_(torch.eye(3, device=final.weight.device))
            if final.bias is not None:
                head.weight[:, -1].copy_(-final.bias[3:])
        return head

    def forward(self, batch, x, u):
        from genie3.generation.utils.geo_utils import compute_noisy_structure_frames
        model = self.denoiser
        time = 1 - u
        frame = compute_noisy_structure_frames(
            batch=batch, xl=x, legacy=not hasattr(model, "sequence_net")
        )
        initial = model.single_feature_net(batch=batch, t=time)
        pair = model.pair_feature_net(batch=batch, fi=frame, si=initial)
        single, pair = model.pair_transform_net(si=initial, zij=pair, mask=batch["token_mask"])
        single, frame = model.structure_net.forward_backbone(batch, frame, initial, single, pair)
        _, _, a, b = cosine_coefficients(u, self.n_timestep)
        a, b = a[:, None, None], b[:, None, None]
        inverse = frame.rots.transpose(-1, -2)
        latent = torch.cat((
            b * single,
            b * rotate(inverse, x - frame.trans),
            a * rotate(inverse, x),
            b.expand(*x.shape[:-1], 1),
        ), dim=-1)
        return latent, frame.rots


class ParallelStudent(nn.Module):
    def __init__(self, backbone, head, config):
        super().__init__()
        self.config = copy.deepcopy(config)
        self.backbone = backbone
        self.heads = nn.ModuleList(copy.deepcopy(head) for _ in range(config["N"]))
        self.register_buffer("grid", torch.tensor(
            config.get("time_grid", torch.linspace(0, 1, config["N"] + 1).tolist()),
            dtype=torch.float32,
        ))

    def forward(self, batch, x, u):
        latent, rotation = self.backbone(batch, x, u)
        weights = torch.stack([head.weight for head in self.heads])
        local = torch.einsum("btc,hoc->bhto", latent, weights)
        return rotate(rotation[:, None], local) * batch["gt_atom_mask"][:, None, :, None]

    @torch.no_grad()
    def fused_heads(self, nfe):
        """Fuse parameters before execution; no head ensemble at inference."""
        length = block_length(self.config, nfe)
        fused = []
        for start in range(0, self.config["N"], length):
            dt = self.grid[start:start + length + 1].diff()
            weights = dt / dt.sum()
            # Meta initialization consumes no RNG: matched teacher/student seeds
            # must generate the same noise, independently of the fusion length.
            head = nn.Linear(self.heads[0].in_features, 3, bias=False, device="meta")
            weight = sum(weights[j] * self.heads[start + j].weight for j in range(length))
            head.weight = nn.Parameter(weight, requires_grad=False)
            fused.append(head)
        return fused

    @torch.no_grad()
    def sample(self, batch, nfe, initial_noise=None, solver="euler"):
        if solver not in ("euler", "ddim"):
            raise ValueError("Student solver must be euler or ddim")
        heads = self.fused_heads(nfe)
        length = self.config["N"] // nfe
        x = torch.randn_like(batch["gt_atom_positions"]) if initial_noise is None else initial_noise.clone()
        mask = batch["gt_atom_mask"][..., None]
        x *= mask
        for index, head in enumerate(heads):
            start, stop = index * length, (index + 1) * length
            u = self.grid[start].expand(x.shape[0])
            latent, rotation = self.backbone(batch, x, u)
            velocity = rotate(rotation, head(latent)) * mask
            if solver == "euler":
                x = (x + (self.grid[stop] - self.grid[start]) * velocity) * mask
            else:
                next_u = self.grid[stop].expand(x.shape[0])
                alpha, sigma, a, b = (v[:, None, None] for v in cosine_coefficients(u, self.backbone.n_timestep))
                next_alpha, next_sigma, _, _ = (
                    v[:, None, None] for v in cosine_coefficients(next_u, self.backbone.n_timestep)
                )
                eps = (velocity - a * x) / b
                clean = (x - sigma * eps) / alpha
                x = (next_alpha * clean + next_sigma * eps) * mask
        return {"xl": x}


class VelocityTeacher(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head
        self.requires_grad_(False)
        self.eval()

    def forward(self, batch, x, u):
        latent, rotation = self.backbone(batch, x, u)
        return rotate(rotation, self.head(latent)) * batch["gt_atom_mask"][..., None]

    @torch.no_grad()
    def integrate(self, batch, x, start, stop, substeps=1):
        """Deterministic DDIM integration of the teacher probability-flow ODE."""
        mask = batch["gt_atom_mask"][..., None]
        for step in range(substeps):
            u = start + (stop - start) * (step / substeps)
            next_u = start + (stop - start) * ((step + 1) / substeps)
            alpha, sigma, a, b = (v[:, None, None] for v in cosine_coefficients(u, self.backbone.n_timestep))
            next_alpha, next_sigma, _, _ = (
                v[:, None, None] for v in cosine_coefficients(next_u, self.backbone.n_timestep)
            )
            eps = (self(batch, x, u) - a * x) / b
            clean = (x - sigma * eps) / alpha
            x = (next_alpha * clean + next_sigma * eps) * mask
        return x

    @torch.no_grad()
    def sample(self, batch, nfe, initial_noise=None, native_schedule=False, euler=False):
        if nfe < 1:
            raise ValueError("NFE must be positive")
        n_timestep = self.backbone.n_timestep
        if native_schedule and n_timestep % nfe:
            raise ValueError("Native Genie DDIM requires teacher NFE to divide n_timestep")
        if native_schedule:
            if euler:
                x = torch.randn_like(batch["gt_atom_positions"]) if initial_noise is None else initial_noise.clone()
                mask = batch["gt_atom_mask"][..., None]
                x *= mask
                step_size = n_timestep // nfe
                for step in reversed(range(1, n_timestep + 1, step_size)):
                    start = x.new_full((x.shape[0],), 1 - step / n_timestep)
                    stop = x.new_full((x.shape[0],), 1 - max(step - step_size, 0) / n_timestep)
                    x = (x + (stop - start)[:, None, None] * self(batch, x, start)) * mask
                return {"xl": x}
            from genie3.generation.diffusion.schedule import get_betas
            from genie3.generation.diffusion.sampler.ddim import DDIMSampler

            sampler = DDIMSampler(
                n_sample_step=nfe, direction_scale=1.0, noise_scale=1.0,
                eta=0.0, verbose=False,
            )
            sampler.set_n_timestep(n_timestep)
            sampler.set_betas(get_betas(n_timestep, "cosine").to(batch["gt_atom_positions"].device))
            x = torch.randn_like(batch["gt_atom_positions"]) if initial_noise is None else initial_noise.clone()
            step_size = n_timestep // nfe
            for step in reversed(range(1, n_timestep + 1, step_size)):
                times = torch.full((x.shape[0],), step, device=x.device, dtype=torch.long)
                x = sampler._step(self.backbone.denoiser, batch, x, times, step_size)
            return {"xl": x}
        x = torch.randn_like(batch["gt_atom_positions"]) if initial_noise is None else initial_noise.clone()
        x *= batch["gt_atom_mask"][..., None]
        for index in range(nfe):
            start = x.new_full((x.shape[0],), index / nfe)
            stop = x.new_full((x.shape[0],), (index + 1) / nfe)
            if euler:
                x = (x + (stop - start)[:, None, None] * self(batch, x, start)) * batch["gt_atom_mask"][..., None]
            else:
                x = self.integrate(batch, x, start, stop)
        return {"xl": x}


def parallel_decoding_loss(student, teacher, batch):
    config, grid = student.config, student.grid
    clean = batch["gt_atom_positions"]
    size = clean.shape[0]
    device = clean.device
    n = torch.randint(config["N"] // config["L_min"], (size,), device=device) * config["L_min"]
    width = (config["N"] - n).clamp(max=config["L_max"])
    k = n + (torch.rand(size, device=device) * width).long()
    alpha, sigma, _, _ = cosine_coefficients(grid[n], student.backbone.n_timestep)
    mask = batch["gt_atom_mask"][..., None]
    x = (alpha[:, None, None] * clean + sigma[:, None, None] * torch.randn_like(clean)) * mask
    velocities = student(batch, x, grid[n])
    with torch.no_grad():
        indices = torch.arange(config["N"], device=device)[None]
        prefix_mask = (indices >= n[:, None]) & (indices < k[:, None])
        # X_k is the state at t_k: only intervals n,...,k-1 precede it.
        dt = grid.diff()[None] * prefix_mask
        x_k = (x + (dt[:, :, None, None] * velocities.detach()).sum(dim=1)) * mask
        end = teacher.integrate(batch, x_k, grid[k], grid[k + 1], config["teacher_substeps"])
        target = (end - x_k) / (grid[k + 1] - grid[k])[:, None, None]
    selected = velocities[torch.arange(size, device=device), k]
    per_sample = ((selected - target).square() * mask).sum(dim=(1, 2))
    return (per_sample / (3 * mask.sum(dim=(1, 2)).clamp_min(1))).mean()


def build_teacher(config):
    """Load an actual Genie checkpoint strictly, never silently random weights."""
    from genie3.generation.config.registry import get_config
    from genie3.generation.model.registry import get_model
    model_config = get_config(config["teacher"]["config"])
    if model_config.diffusion.name != "ddpm" or model_config.diffusion.diffusion.schedule != "cosine":
        raise ValueError("PDD currently supports Genie DDPM with cosine noise schedule")
    model = get_model(model_config.model)
    checkpoint = torch.load(config["teacher"]["checkpoint"], map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    state = {k.replace("_orig_mod.", "").replace(".linear_motif_template.", ".linear_cond_template."): v for k, v in state.items()}
    model.load_state_dict({k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.")}, strict=True)
    backbone = GenieVelocityBackbone(model, model_config.diffusion.diffusion.n_timestep)
    return VelocityTeacher(backbone, backbone.initial_head()), model_config


def build_student(teacher, config):
    student = ParallelStudent(copy.deepcopy(teacher.backbone), teacher.head, config)
    # Deepcopy preserves the frozen teacher flags; train only active backbone modules.
    student.requires_grad_(True)
    student.backbone.denoiser.structure_net.net[-1].bb_update.linear.requires_grad_(False)
    if hasattr(student.backbone.denoiser, "sequence_net"):
        student.backbone.denoiser.sequence_net.requires_grad_(False)
    return student


def load_student(checkpoint_path, device="cpu"):
    """Inference needs only the unfused checkpoint, not teacher weight files."""
    from ml_collections import ConfigDict
    from genie3.generation.model.registry import get_model
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("pdd_format") != 1:
        raise ValueError("Not an unfused PDD checkpoint (pdd_format=1)")
    config = validate_config(checkpoint["pdd_config"])
    backbone = GenieVelocityBackbone(get_model(ConfigDict(checkpoint["model_config"])), checkpoint["n_timestep"])
    student = ParallelStudent(backbone, backbone.initial_head(), config)
    state = {k.removeprefix("student."): v for k, v in checkpoint["state_dict"].items() if k.startswith("student.")}
    student.load_state_dict(state, strict=True)
    return student.to(device).eval(), checkpoint
