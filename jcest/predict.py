# -*- coding: utf-8 -*-
"""Prediction with a trained J-CEST model.

For every fully sampled test case the learned sampling mask is applied,
the reconstruction module produces the saturation images and the
quantification module produces the metabolic maps.  The results are saved
as a .mat file per case.
"""
import os

import tensorflow as tf
import scipy.io as scio

from .config import Config
from .data import load_cases
from .train import build_jcest, quantification_input
from .utils import set_seed


def predict(cfg: Config, data_dir: str = None, output_dir: str = None):
    """Run inference on all cases in *data_dir* and save .mat predictions."""
    set_seed(cfg.seed)
    data_dir = cfg.test_dir if data_dir is None else data_dir
    output_dir = os.path.join(cfg.checkpoint_dir, "predictions") if output_dir is None else output_dir
    os.makedirs(output_dir, exist_ok=True)

    sampling, reconstruction, quantification = build_jcest(cfg)

    reconstruction_path = os.path.join(cfg.checkpoint_dir, "jcest_%s.h5" % cfg.reconstruction)
    if not os.path.exists(reconstruction_path):
        raise FileNotFoundError("Checkpoint not found: " + reconstruction_path)
    reconstruction.load_weights(reconstruction_path)

    quant_path = os.path.join(cfg.checkpoint_dir, "quant.h5")
    if os.path.exists(quant_path):
        quantification.load_weights(quant_path)

    cases = load_cases(data_dir, cfg)
    for index, case in enumerate(cases):
        images = tf.constant(case["images"])
        coil_maps = tf.constant(case["coil_maps"])
        magnitude_target = tf.constant(case["magnitude"])
        maps_target = tf.constant(case["quantitative_maps"])
        mask = tf.constant(case["brain_mask"])

        atb = sampling.encode(coil_maps, images)
        recon = reconstruction(coil_maps, atb)
        magnitude = tf.abs(recon)

        quant_input = quantification_input(magnitude)[None]
        maps = quantification(quant_input)[0] * mask[..., None]

        out_path = os.path.join(output_dir, "case_%03d.mat" % index)
        result = {
            "magnitude": magnitude.numpy(),
            "magnitude_target": magnitude_target.numpy(),
            "quantitative_maps": maps.numpy(),
            "quantitative_maps_target": maps_target.numpy(),
            "brain_mask": mask.numpy(),
        }
        for k, variable in enumerate(sampling.ky):
            result["ky_%d" % k] = variable.numpy()
        scio.savemat(out_path, result)
        print("saved", out_path)

    return output_dir
