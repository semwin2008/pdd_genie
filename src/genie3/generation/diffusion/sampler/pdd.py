"""Deterministic parallel decoding sampler for a distilled student."""

import torch

from genie3.generation.diffusion.sampler.ddim import DDIMSampler


class PDDSampler(DDIMSampler):
    def __init__(self, n_grid: int, nfe: int, l_max: int,
                 predict_sequence: bool = True):
        if n_grid < 1 or nfe < 1 or n_grid % nfe or n_grid // nfe > l_max:
            raise ValueError("PDD requires N % NFE == 0 and N/NFE <= L_max")
        super().__init__(n_sample_step=nfe, direction_scale=1.0, noise_scale=0.0,
                         eta=0.0, verbose=False, predict_sequence=predict_sequence)
        self.n_grid = n_grid
        self.nfe = nfe
        self.l_max = l_max

    def sample(self, model, batch):
        mask = batch["gt_atom_mask"].unsqueeze(-1)
        x = torch.randn_like(batch["gt_atom_positions"]) * mask
        count = self.n_grid // self.nfe
        with torch.inference_mode():
            for index in range(0, self.n_grid, count):
                x = (x + (count / self.n_grid) *
                     model.fused_velocity(batch, x, index, count)) * mask
            result = {"xl": x}
            if self.predict_sequence:
                result["ai"] = self._sample_sequence(model, dict(batch), x)
        return result
