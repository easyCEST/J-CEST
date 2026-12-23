# -*- coding: utf-8 -*-
"""Dataset preparation for J-CEST.

Each case is stored as a ``.mat`` file with four fields:

* ``saturation_images`` - (H, W, 33) complex, fully sampled saturation
  images at 33 frequency offsets
* ``coil_maps`` - (H, W, C) complex, coil sensitivity maps
* ``quantitative_maps`` - (H, W, 6) float, reference quantitative maps
* ``brain_mask`` - (H, W) float, brain / tissue mask

The 20 offsets used in the paper are selected with
:data:`jcest.config.OFFSET_INDICES`.
"""
import numpy as np

from .config import Config
from .utils import list_mat_files, load_mat


def prepare_case(case: dict, cfg: Config) -> dict:
    """Convert one raw case into the tensors used by training/inference.

    Returns a dictionary with

    ``images``      (n_offsets, H, W) complex   normalised fully-sampled images
    ``coil_maps``   (C, H, W)         complex   coil sensitivities
    ``magnitude``   (n_offsets, H, W) float     |images| (reconstruction target)
    ``quantitative_maps``  (H, W, n_maps)  float   quantitative-map targets
    ``brain_mask``  (H, W)            float
    """
    indices = list(cfg.offset_indices)
    images = np.asarray(case["saturation_images"])[:, :, indices]
    images = np.transpose(images, (2, 0, 1)).astype(np.complex64)
    images = images / (np.mean(np.abs(images)) + 1e-12)

    coil_maps = np.asarray(case["coil_maps"])
    coil_maps = np.transpose(coil_maps, (2, 0, 1)).astype(np.complex64)

    brain_mask = np.asarray(case["brain_mask"], dtype=np.float32)
    quantitative_maps = np.asarray(case["quantitative_maps"], dtype=np.float32) * brain_mask[..., None]

    return {
        "images": images,
        "coil_maps": coil_maps,
        "magnitude": np.abs(images).astype(np.float32),
        "quantitative_maps": quantitative_maps,
        "brain_mask": brain_mask,
    }


def load_cases(directory: str, cfg: Config):
    """Load and prepare all .mat cases in *directory* (kept in memory)."""
    cases = []
    for path in list_mat_files(directory):
        cases.append(prepare_case(load_mat(path), cfg))
    return cases
