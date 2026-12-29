"""
ESMFold handler for the Genie pipeline.

Wraps the ESMFold model for single-sequence protein structure prediction,
handling model loading, inference, and output organization.
"""

import os
import json
import torch
import logging
import numpy as np
from argparse import Namespace
from collections import defaultdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

import esm
from omegaconf import DictConfig, ListConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode

from genie3.evaluation.model.fold.base import FoldHandler
from genie3.evaluation.utils.parse import parse_fasta


def _load_esm_checkpoint(relative):
    cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / Path(relative).name
    if not path.is_file():
        torch.hub.download_url_to_file(
            f"https://dl.fbaipublicfiles.com/fair-esm/{relative}", str(path)
        )
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def _load_esm2_for_folding():
    """Load the official language model directly in ESMFold's half precision."""
    name = "esm2_t36_3B_UR50D"
    model_data = _load_esm_checkpoint(f"models/{name}.pt")
    regression_data = _load_esm_checkpoint(f"regression/{name}-contact-regression.pt")
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        return esm.pretrained.load_model_and_alphabet_core(name, model_data, regression_data)
    finally:
        torch.set_default_dtype(dtype)


class ESMFoldHandler(FoldHandler):
    """FoldHandler implementation using the ESMFold model."""

    NAME = 'esmfold'

    def setup(self):
        """
        Load the ESMFold model from the ESM library and move it to the device.
        """
        if self.version not in ['unconditional', 'scaffold']:
            logging.error(f'Invalid version: {self.version}')
            exit(0)

        self.model = None
        if self.preload:
            # Official ESM checkpoints include the model configuration alongside
            # tensors. Limit the additional allowlist to this checkpoint load.
            with torch.serialization.safe_globals([
                Namespace, defaultdict, dict, Any,
                DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode,
            ]):
                from esm.esmfold.v1.esmfold import ESMFold

                checkpoint = _load_esm_checkpoint("models/esmfold_3B_v1.pt")
                with patch.object(esm.pretrained, "esm2_t36_3B_UR50D", _load_esm2_for_folding):
                    self.model = ESMFold(esmfold_config=checkpoint["cfg"]["model"])
                missing, _ = self.model.load_state_dict(checkpoint["model"], strict=False)
                missing = [name for name in missing if not name.startswith("esm.")]
                if missing:
                    raise RuntimeError(f"Missing ESMFold checkpoint parameters: {missing}")
                del checkpoint
            self.model = self.model.eval().to(self.device)

    def fold(self, structures_dir):
        """
        Fold all sequences in the input FASTA and save predicted structures.

        Reads sequences from structures_dir/input.fasta, runs ESMFold inference
        on each, and writes per-sequence PDB files to structures_dir.

        Args:
            structures_dir: Directory containing input.fasta and where output
                            PDB files will be written
        """

        # Sanity check
        sequences_filepath = os.path.join(structures_dir, 'input.fasta')
        if not os.path.exists(sequences_filepath):
            logging.error('Missing sequences filepath')
            exit(0)

        # Load sequences
        seq_by_name = parse_fasta(sequences_filepath)

        # Iterate
        for name in seq_by_name:

            # Set up
            outdir = os.path.join(structures_dir, name)
            os.makedirs(outdir)

            # Predict
            with torch.no_grad():
                output = self.model.infer(seq_by_name[name], num_recycles=3)
                pdb_str = self.model.output_to_pdb(output)[0]
                pae = (output['aligned_confidence_probs'].cpu().numpy()[0] * np.arange(64)).mean(-1) * 31
                mask = output['atom37_atom_exists'].cpu().numpy()[0, :, 1] == 1
                pae = pae[mask,:][:,mask]
                plddt = output["plddt"][0, :, 1]
            
            # Save
            with open(os.path.join(outdir, f'{name}.pdb'), 'w') as file:
                file.write(pdb_str)
            with open(os.path.join(outdir, f'scores_{name}.json'), 'w') as file:
                out = {
                    'plddt': plddt.tolist(),
                    'pae': pae.tolist()
                }
                json.dump(out, file, indent=4)

    def _compile_filepath(self, design_filepath):
        """
        Parse name, domain, and file paths from an ESMFold design filepath.

        Args:
            design_filepath: Path to the predicted PDB file

        Returns:
            dict: 'name', 'domain', 'design_filepath', 'info_filepath'
        """
        sample_name = design_filepath.split('/')[-2]
        domain_name = sample_name.split('-')[0]
        resample_index = int(sample_name.split('-')[-1].split('_')[-1])

        elts = design_filepath.split('/')
        elts = elts[:-1] + ['scores_' + elts[-1].replace('.pdb', '.json')]
        info_filepath = '/'.join(elts)

        return {
            'name': sample_name,
            'domain': domain_name,
            'resample_id': resample_index,
            'design_filepath': design_filepath,
            'info_filepath': info_filepath
        }

    def _compile_rank(self, design_filepath):
        """
        Return rank 1 for ESMFold (single-model, no ranking).

        Args:
            design_filepath: Path to the predicted PDB file (unused)

        Returns:
            dict: {'rank': 1}
        """
        return {}
    
    def _compile_confidence(self, info_filepath):
        """
        Extract pLDDT and pAE from an ESMFold JSON file.

        Args:
            info_filepath: Path to the JSON scores file

        Returns:
            dict: 'plddt', 'pae'
        """
        with open(info_filepath) as file:
            info = json.load(file)
        return {
            'plddt': np.array(info['plddt']),
            'pae': np.array(info['pae'])
        }
    
    def _compile_ipsae(self, info_filepath, design_filepath):
        """
        Not implemented for ESMFold (no ipSAE output).

        Args:
            info_filepath: Path to the JSON scores file
            design_filepath: Path to the predicted structure file
        """
        return {}
