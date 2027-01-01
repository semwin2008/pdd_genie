"""Single-GPU distillation using Genie's own training feature pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from genie3.distillation.core import (FlowTeacher, ParallelStudent, distillation_loss,
                                      load_genie_backbone, validate_schedule)
from genie3.generation.config.registry import get_config
from genie3.generation.data.data_module import GenieDataModule
from genie3.generation.diffusion.schedule import get_betas
from genie3.generation.model.registry import get_model
from genie3.generation.utils.feat_utils import prepare_tensor_features


def main(argv=None):
    parser = argparse.ArgumentParser(description="Distil Genie with parallel decoding")
    parser.add_argument("--config", default="distillation.yaml")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args(argv)
    spec = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    model_spec, train_spec = spec["model"], spec["training"]
    n, l_min, l_max, nfe = (int(model_spec[key]) for key in
                              ("N", "L_min", "L_max", "NFE"))
    validate_schedule(n, l_min, l_max, nfe)
    substeps = int(train_spec.get("teacher_substeps", 1))
    if substeps < 1:
        raise ValueError("teacher_substeps must be positive")
    precision = train_spec.get("precision", "fp32")
    if precision not in ("fp32", "bf16"):
        raise ValueError("precision must be 'fp32' or 'bf16'")
    if not torch.cuda.is_available():
        raise RuntimeError("Distillation requires a CUDA GPU")
    device = torch.device("cuda")
    torch.manual_seed(int(train_spec.get("seed", 100)))

    genie_config = get_config(spec["teacher"]["config"])
    requested_batch_size = train_spec.get("batch_size", "auto")
    if requested_batch_size == "auto":
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        if "GB10" in torch.cuda.get_device_name(device):
            # GB10 uses unified memory. CUDA's free counter excludes reclaimable
            # Linux page cache, so use MemAvailable for this device.
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    host_available = int(line.split()[1]) * 1024
                    free_bytes = max(free_bytes, min(total_bytes, host_available))
                    break
        batch_size = max(1, min(8, free_bytes // (16 * 1024**3)))
    else:
        batch_size = int(requested_batch_size)
        if batch_size < 1:
            raise ValueError("batch_size must be positive or 'auto'")
    print(f"training batch_size={batch_size}", flush=True)
    if batch_size > 1:
        # Mixed lengths create padding with missing atoms in Genie batches.
        # The distillation loss already masks those positions.
        genie_config.data.drop_if_missing_atom = False
    if train_spec.get("afdb_datadir"):
        if "pinder" in genie_config.data.dataset:
            del genie_config.data.dataset["pinder"]
        genie_config.data.dataset.afdb.datadir = train_spec["afdb_datadir"]
        genie_config.data.dataset.afdb.weight = 1.0
    for generator_config in genie_config.data.dataset.values():
        generator_config.batch_size = batch_size
    diffusion_cfg = genie_config.diffusion.diffusion
    betas = get_betas(diffusion_cfg.n_timestep, diffusion_cfg.schedule)
    alphas = torch.cumprod(1 - betas, dim=0)
    teacher = FlowTeacher(get_model(genie_config.model), alphas, n)
    load_genie_backbone(teacher.backbone, spec["teacher"]["checkpoint"])
    backbone = get_model(genie_config.model)
    backbone.load_state_dict(teacher.backbone.state_dict())
    student = ParallelStudent(backbone, l_max, alphas, teacher.head)
    student.n_grid = n
    teacher.to(device).eval().requires_grad_(False)
    student.to(device).train()
    optimizer = torch.optim.Adam(student.parameters(), lr=float(train_spec.get("lr", 1e-5)))
    checkpoint_path = Path(args.checkpoint or train_spec.get(
        "checkpoint", "runs/distillation/student.pt"))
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
    max_steps = int(args.max_steps if args.max_steps is not None else train_spec["max_steps"])
    save_every = int(train_spec.get("save_every", 1000))
    if max_steps < 1 or save_every < 1:
        raise ValueError("max_steps and save_every must be positive")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    for step in range(start_step + 1, max_steps + 1):
        raw = next(iterator)
        batch = prepare_tensor_features(raw[1], device=device, reduce_dim=0)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=precision == "bf16"):
            loss = distillation_loss(student, teacher, batch, n, l_min, l_max, substeps)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}: {loss.item()}")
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
