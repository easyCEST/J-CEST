# -*- coding: utf-8 -*-
"""Small helpers shared by the training and prediction code."""
import os
import random

import numpy as np
import scipy.io as scio
import tensorflow as tf


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and TensorFlow for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def to_complex(tensor: tf.Tensor) -> tf.Tensor:
    """(..., 2) real/imag tensor -> complex tensor."""
    return tf.complex(tensor[..., 0], tensor[..., 1])


def to_channels(tensor: tf.Tensor) -> tf.Tensor:
    """Complex (...,) tensor -> (..., 2) real/imag tensor."""
    return tf.stack([tf.math.real(tensor), tf.math.imag(tensor)], axis=-1)


def soft_threshold(x: tf.Tensor, threshold: tf.Tensor) -> tf.Tensor:
    """Complex soft thresholding, safe when |x| approaches zero."""
    magnitude = tf.abs(x)
    scale = tf.maximum(magnitude - threshold, 0.0) / (magnitude + 1e-10)
    return x * tf.cast(scale, x.dtype)


def list_mat_files(directory: str):
    """Return all .mat files below *directory* (sorted, deterministic)."""
    files = []
    for root, _, names in os.walk(directory):
        for name in names:
            if name.endswith(".mat"):
                files.append(os.path.join(root, name))
    return sorted(files)


def load_mat(path: str) -> dict:
    """Load a .mat case and return the four arrays used by J-CEST."""
    mat = scio.loadmat(path)
    return {
        "saturation_images": np.asarray(mat["saturation_images"]),    # (H, W, 33) complex
        "coil_maps": np.asarray(mat["coil_maps"]),         # (H, W, C)  complex
        "quantitative_maps": np.asarray(mat["quantitative_maps"]),      # (H, W, 6)  float
        "brain_mask": np.asarray(mat["brain_mask"], dtype=np.float32),  # (H, W)
    }


def save_mat(path: str, **arrays) -> None:
    """Save arrays to a .mat file (float/complex arrays only)."""
    scio.savemat(path, {k: np.asarray(v) for k, v in arrays.items()})
