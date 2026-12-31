"""Numerical and integration contracts for Genie PDD (no downloaded weights)."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from genie3.generation.config.model.v1 import config as v1_config
from genie3.generation.diffusion.schedule import get_betas
from genie3.generation.diffusion.sampler.ddim import DDIMSampler
from genie3.generation.distillation import (
    GenieVelocityBackbone, ParallelStudent, VelocityTeacher, block_length,
    build_student, cosine_coefficients, load_student, parallel_decoding_loss,
    rotate, validate_config,
)
from genie3.generation.model.implementation.v1 import V1Denoiser
from genie3.generation.utils.feat_utils import (
    batchify_np_features, create_np_features_from_length, prepare_tensor_features,
)


def tiny_config():
    cfg = copy.deepcopy(v1_config)
    for section in (cfg.single_feature_net, cfg.pair_feature_net, cfg.pair_transform_net,
                    cfg.sequence_net, cfg.structure_net):
        section.c_s = 16
    cfg.pair_feature_net.c_z = 8
    cfg.structure_net.c_z = 8
    cfg.pair_transform_net.update({
        "c_p": 8, "n_pair_transform_layer": 1, "c_hidden_mul": 8,
        "c_hidden_ipa": 4, "n_head_ipa": 2, "n_global_token": 2,
        "enable_activation_checkpointing": False,
    })
    cfg.structure_net.update({
        "n_structure_layer": 2, "n_structure_block": 2,
        "c_hidden_ipa": 4, "n_head_ipa": 2,
    })
    return cfg


def settings():
    return {"N": 8, "L_min": 1, "L_max": 8, "NFE": 2, "BATCH_SIZE": 2,
            "LR": 1e-4, "teacher_substeps": 2, "max_steps": 1}


def features():
    np_batch = batchify_np_features([create_np_features_from_length(7), create_np_features_from_length(5)])
    batch = prepare_tensor_features({k: torch.as_tensor(v) for k, v in np_batch.items()})
    batch["gt_atom_positions"] = torch.randn_like(batch["gt_atom_positions"]) * batch["gt_atom_mask"][..., None]
    return batch


class DistillationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(3)
        self.architecture = tiny_config()
        self.original = V1Denoiser(self.architecture).eval()
        backbone = GenieVelocityBackbone(self.original, 1000)
        self.teacher = VelocityTeacher(backbone, backbone.initial_head())
        self.student = build_student(self.teacher, settings()).eval()
        self.batch = features()

    def test_continuous_schedule_matches_genie_at_every_integer_time(self):
        steps = torch.arange(1001)
        u = 1 - steps.float() / 1000
        alpha, sigma, _, _ = cosine_coefficients(u, 1000)
        expected = torch.cumprod(1 - get_betas(1000, "cosine"), 0)
        torch.testing.assert_close(alpha.square(), expected, atol=4e-7, rtol=3e-4)
        torch.testing.assert_close(sigma.square(), 1 - expected, atol=4e-7, rtol=3e-4)

    def test_initial_teacher_head_is_exact_genie_velocity(self):
        x = self.batch["gt_atom_positions"]
        u = torch.tensor([0.0, 0.7])
        out = self.original(self.batch, x, 1 - u)["xl"]
        _, _, a, b = cosine_coefficients(u, 1000)
        expected = (a[:, None, None] * x + b[:, None, None] * (x - out))
        expected *= self.batch["gt_atom_mask"][..., None]
        torch.testing.assert_close(self.teacher(self.batch, x, u), expected, rtol=2e-4, atol=5e-3)
        parallel = self.student(self.batch, x, u)
        for head in range(settings()["N"]):
            torch.testing.assert_close(parallel[:, head], expected, rtol=2e-4, atol=5e-3)

    def test_teacher_interval_matches_original_ddim(self):
        x = self.batch["gt_atom_positions"]
        u, stop = torch.tensor([0.1, 0.5]), torch.tensor([0.2, 1.0])
        alpha, sigma, _, _ = (v[:, None, None] for v in cosine_coefficients(u, 1000))
        alpha_next, sigma_next, _, _ = (v[:, None, None] for v in cosine_coefficients(stop, 1000))
        eps = x - self.original(self.batch, x, 1 - u)["xl"]
        expected = (alpha_next * (x - sigma * eps) / alpha + sigma_next * eps)
        expected *= self.batch["gt_atom_mask"][..., None]
        torch.testing.assert_close(self.teacher.integrate(self.batch, x, u, stop), expected, atol=3e-5, rtol=3e-5)

    def test_teacher_interval_matches_native_ddim_step_at_same_times(self):
        sampler = DDIMSampler(
            n_sample_step=4, direction_scale=1.0, noise_scale=1.0,
            eta=0.0, verbose=False,
        )
        sampler.set_n_timestep(1000)
        sampler.set_betas(get_betas(1000, "cosine"))
        x = self.batch["gt_atom_positions"]
        step = torch.tensor([751, 251])
        native = sampler._step(self.original, self.batch, x, step, 250)
        start = 1 - step.float() / 1000
        stop = 1 - (step.float() - 250) / 1000
        wrapped = self.teacher.integrate(self.batch, x, start, stop)
        torch.testing.assert_close(wrapped, native, atol=2e-3, rtol=2e-3)

    def test_native_teacher_sampling_matches_genie_sampler(self):
        sampler = DDIMSampler(
            n_sample_step=4, direction_scale=1.0, noise_scale=1.0,
            eta=0.0, verbose=False,
        )
        sampler.set_n_timestep(1000)
        sampler.set_betas(get_betas(1000, "cosine"))
        raw = batchify_np_features([create_np_features_from_length(7)])
        batch = prepare_tensor_features({key: torch.as_tensor(value) for key, value in raw.items()})
        torch.manual_seed(17)
        native = sampler.sample(self.original, batch)["xl"]
        torch.manual_seed(17)
        wrapped = self.teacher.sample(batch, 4, native_schedule=True)["xl"]
        torch.testing.assert_close(wrapped, native, atol=2e-3, rtol=2e-3)
        with self.assertRaises(ValueError):
            self.teacher.sample(batch, 16, native_schedule=True)

    def test_native_teacher_euler_uses_ddim_time_grid(self):
        raw = batchify_np_features([create_np_features_from_length(7)])
        batch = prepare_tensor_features({key: torch.as_tensor(value) for key, value in raw.items()})
        torch.manual_seed(17)
        noise = torch.randn_like(batch["gt_atom_positions"])
        actual = self.teacher.sample(batch, 4, initial_noise=noise, native_schedule=True, euler=True)["xl"]
        mask = batch["gt_atom_mask"][..., None]
        expected = noise * mask
        for step in (751, 501, 251, 1):
            start = expected.new_full((expected.shape[0],), 1 - step / 1000)
            stop = expected.new_full((expected.shape[0],), 1 - max(step - 250, 0) / 1000)
            expected = (expected + (stop - start)[:, None, None] * self.teacher(batch, expected, start)) * mask
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_initial_student_matches_teacher_euler_on_same_grid(self):
        noise = torch.randn_like(self.batch["gt_atom_positions"])
        student = self.student.sample(self.batch, 2, noise)["xl"]
        teacher = self.teacher.sample(self.batch, 2, noise, euler=True)["xl"]
        torch.testing.assert_close(student, teacher, atol=5e-4, rtol=5e-4)

    def test_initial_student_matches_teacher_ddim_on_same_grid(self):
        noise = torch.randn_like(self.batch["gt_atom_positions"])
        student = self.student.sample(self.batch, 2, noise, solver="ddim")["xl"]
        teacher = self.teacher.sample(self.batch, 2, noise)["xl"]
        torch.testing.assert_close(student, teacher, atol=2e-3, rtol=2e-3)

    def test_fusion_is_exact_for_nonuniform_grid(self):
        cfg = settings()
        cfg["time_grid"] = [0, .02, .08, .15, .31, .5, .7, .9, 1]
        student = ParallelStudent(copy.deepcopy(self.student.backbone), self.teacher.head, cfg).eval()
        with torch.no_grad():
            for head in student.heads:
                head.weight.add_(torch.randn_like(head.weight) * .01)
        x, u = self.batch["gt_atom_positions"], torch.tensor([.1, .2])
        latent, rotation = student.backbone(self.batch, x, u)
        velocities = student(self.batch, x, u)
        snapshot = copy.deepcopy(student.state_dict())
        rng = torch.get_rng_state().clone()
        for nfe in (1, 2, 4, 8):
            length = cfg["N"] // nfe
            for index, fused in enumerate(student.fused_heads(nfe)):
                start = index * length
                dt = student.grid[start:start + length + 1].diff()
                expected = (velocities[:, start:start + length] * (dt / dt.sum())[None, :, None, None]).sum(1)
                actual = rotate(rotation, fused(latent)) * self.batch["gt_atom_mask"][..., None]
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        for key in snapshot:
            torch.testing.assert_close(snapshot[key], student.state_dict()[key])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_inference_runs_exactly_nfe_backbones_and_no_unfused_heads(self):
        calls = []
        handle = self.student.backbone.register_forward_hook(lambda *args: calls.append(1))
        handles = [head.register_forward_hook(lambda *args: self.fail("unfused head evaluated")) for head in self.student.heads]
        out = self.student.sample(self.batch, 2)
        self.assertEqual(len(calls), 2)
        self.assertTrue(torch.isfinite(out["xl"]).all())
        self.assertTrue((out["xl"][1, 5:] == 0).all())
        handle.remove()
        for handle in handles:
            handle.remove()

    def test_distillation_gradients_reach_student_only(self):
        loss = parallel_decoding_loss(self.student, self.teacher, self.batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in self.student.backbone.parameters()))
        self.assertTrue(any(p.weight.grad is not None and p.weight.grad.abs().sum() > 0 for p in self.student.heads))

    def test_prefix_uses_only_preceding_intervals_and_has_no_gradient(self):
        class ConstantBackbone(torch.nn.Module):
            n_timestep = 1000

            def forward(self, batch, x, u):
                return x.new_ones((*x.shape[:-1], 1)), torch.eye(3).expand(*x.shape[:-1], 3, 3)

        class RecordingTeacher:
            def integrate(self, batch, x, start, stop, substeps):
                self.start = x.clone()
                return x + (stop - start)[:, None, None]

        cfg = dict(settings(), N=4, L_max=4, BATCH_SIZE=1)
        student = ParallelStudent(ConstantBackbone(), torch.nn.Linear(1, 3, bias=False), cfg)
        with torch.no_grad():
            for j, head in enumerate(student.heads):
                head.weight.fill_(j + 1)
        batch = {"gt_atom_positions": torch.ones(1, 1, 3), "gt_atom_mask": torch.ones(1, 1)}
        teacher = RecordingTeacher()
        with patch("torch.randint", return_value=torch.tensor([1])), \
             patch("torch.rand", return_value=torch.tensor([.9])), \
             patch("torch.randn_like", return_value=torch.zeros(1, 1, 3)):
            loss = parallel_decoding_loss(student, teacher, batch)
        alpha = cosine_coefficients(torch.tensor([.25]), 1000)[0]
        # n=1, k=3: includes velocities 2 and 3, excludes velocity 4 at k.
        torch.testing.assert_close(teacher.start, (alpha + .25 * 2 + .25 * 3).expand(1, 1, 3))
        torch.testing.assert_close(loss, torch.tensor(9.0))
        loss.backward()
        for head in student.heads[:3]:
            self.assertTrue((head.weight.grad == 0).all())
        torch.testing.assert_close(student.heads[3].weight.grad, torch.full((3, 1), 2.0))

    def test_checkpoint_retains_all_heads_and_reloads_without_teacher_files(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "student.ckpt"
            torch.save({"pdd_format": 1, "pdd_config": settings(), "n_timestep": 1000,
                        "model_config": {"name": "v1", "model": self.architecture.to_dict()},
                        "state_dict": {"student." + k: v for k, v in self.student.state_dict().items()}}, path)
            reloaded, _ = load_student(path)
            self.assertEqual(len(reloaded.heads), settings()["N"])
            noise = torch.randn_like(self.batch["gt_atom_positions"])
            for nfe in (2, 4):
                torch.testing.assert_close(self.student.sample(self.batch, nfe, noise)["xl"],
                                           reloaded.sample(self.batch, nfe, noise)["xl"])

    def test_invalid_config_and_untrained_block_sizes_are_rejected(self):
        validate_config(settings())
        for nfe in (0, 3, 9):
            with self.assertRaises(ValueError):
                block_length(settings(), nfe)
        with self.assertRaises(ValueError):
            block_length(dict(settings(), L_min=2), 8)
        with self.assertRaises(ValueError):
            validate_config(dict(settings(), time_grid=[0] * 9))

    def test_real_conditional_datasets_produce_portable_names_and_features(self):
        from genie3.generation.data.sample_dataset.motif import MotifSampleDataset
        from genie3.generation.data.sample_dataset.target import TargetSampleDataset
        with tempfile.TemporaryDirectory() as temp:
            motif = MotifSampleDataset("data/design/motif_scaffolding/motifbench", 1, "atom14", temp)
            self.assertEqual(len(motif), 30)
            self.assertEqual(motif.tasks[0], "01_1LDB")
            batch, names = motif[[0]]
            self.assertEqual(names, ["01_1LDB_0"])
            self.assertEqual(batch["gt_atom_positions"].shape[-1], 3)
            target = TargetSampleDataset("data/design/binder_design/binderbench", 1, "atom14", "hotspot")
            self.assertEqual(len(target), 10)
            self.assertEqual(target.tasks[0], "01_bhrf1")
            batch, names = target[[0]]
            self.assertEqual(names, ["01_bhrf1_0"])
            self.assertGreater(batch["cond_struct_mask"].sum(), 0)


if __name__ == "__main__":
    unittest.main()
