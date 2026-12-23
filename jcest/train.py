# -*- coding: utf-8 -*-
"""Training of J-CEST.

Two stages are provided:

1. :func:`train_quantification` - pre-train the quantification module Q on
   fully sampled saturation images with the analytical maps as targets.
2. :func:`train_jcest` - jointly optimise the sampling module S, the
   reconstruction module R and (fine-tune) Q with ``L = L_r + mu * L_q``.
"""
import os

import tensorflow as tf
import scipy.io as scio

from .config import Config
from .data import load_cases
from .losses import jcest_loss
from .quantification import ResUNet2D
from .reconstruction import get_reconstruction
from .sampling import SamplingModule, load_initial_mask
from .utils import set_seed


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def quantification_input(magnitude: tf.Tensor) -> tf.Tensor:
    """Normalise saturation magnitudes for the quantification network.

    ``magnitude`` is ``(n_offsets, H, W)``; the result is
    ``(H, W, n_offsets)``.  The first and last offsets serve as the
    reference (normaliser) for the z-spectrum, as in the paper.
    """
    images = tf.transpose(tf.cast(magnitude, tf.float32), [1, 2, 0])
    return 2.0 * images / (images[..., 0:1] + images[..., -1:] + 0.01)


def build_sampling(cfg: Config) -> SamplingModule:
    positions = load_initial_mask(cfg.initial_mask, cfg.n_phase)
    return SamplingModule(positions, cfg.n_phase,
                          cg_iterations=cfg.cg_iterations,
                          cg_lambda=cfg.cg_lambda)


def build_jcest(cfg: Config):
    """Build the sampling, reconstruction and quantification modules."""
    sampling = build_sampling(cfg)
    reconstruction = get_reconstruction(cfg.reconstruction, sampling, cfg)
    quantification = ResUNet2D(base_channels=cfg.quant_base_channels,
                               output_channel=cfg.n_maps)
    return sampling, reconstruction, quantification


def _checkpoint(cfg: Config, name: str) -> str:
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    return os.path.join(cfg.checkpoint_dir, name)


def _apply(optimizer, grads, variables):
    """Apply gradients, skipping variables with ``None`` gradients."""
    pairs = [(g, v) for g, v in zip(grads, variables) if g is not None]
    if pairs:
        optimizer.apply_gradients(pairs)


# ----------------------------------------------------------------------
# stage 1: quantification network
# ----------------------------------------------------------------------
def train_quantification(cfg: Config):
    """Pre-train Q on fully sampled saturation images and reference maps."""
    set_seed(cfg.seed)
    cases = load_cases(cfg.train_dir, cfg)
    model = ResUNet2D(base_channels=cfg.quant_base_channels,
                      output_channel=cfg.n_maps)
    optimizer = tf.keras.optimizers.Adam(learning_rate=cfg.lr)
    mse = tf.keras.losses.MeanSquaredError()

    save_path = _checkpoint(cfg, "quant.h5")
    for epoch in range(1, cfg.epochs + 1):
        total = 0.0
        for case in cases:
            images = tf.constant(quantification_input(case["magnitude"])[None])   # (1, H, W, 20)
            target = tf.constant(case["quantitative_maps"])                                     # (H, W, 6)
            mask = tf.constant(case["brain_mask"])                                 # (H, W)
            with tf.GradientTape() as tape:
                prediction = model(images)[0] * mask[..., None]
                loss = mse(target, prediction)
            grads = tape.gradient(loss, model.trainable_variables)
            _apply(optimizer, grads, model.trainable_variables)
            total += float(loss)
        if epoch % 10 == 0 or epoch == cfg.epochs:
            print("[quant] epoch %d/%d  loss=%.6f" % (epoch, cfg.epochs, total / len(cases)))
            model.save_weights(save_path)
    return model


# ----------------------------------------------------------------------
# stage 2: joint optimisation of S, R and Q
# ----------------------------------------------------------------------
def train_jcest(cfg: Config):
    """Jointly optimise sampling, reconstruction and quantification."""
    set_seed(cfg.seed)
    cases = load_cases(cfg.train_dir, cfg)
    sampling, reconstruction, quantification = build_jcest(cfg)

    # optional warm start from the pre-trained quantification network
    pretrained = _checkpoint(cfg, "quant.h5")
    if os.path.exists(pretrained):
        quantification.load_weights(pretrained)
        print("loaded pre-trained quantification weights:", pretrained)

    # separate optimisers: reconstruction network, sampling positions, Q
    ky_ids = {id(v) for v in sampling.ky}
    reconstruction_vars = [v for v in reconstruction.trainable_variables if id(v) not in ky_ids]
    opt_recon = tf.keras.optimizers.Adam(learning_rate=cfg.lr)
    opt_sampling = tf.keras.optimizers.Adam(learning_rate=cfg.lr_sampling)
    opt_quant = tf.keras.optimizers.Adam(learning_rate=cfg.lr_quant)

    reconstruction_path = _checkpoint(cfg, "jcest_%s.h5" % cfg.reconstruction)
    for epoch in range(1, cfg.epochs + 1):
        total = total_r = total_q = 0.0
        for case in cases:
            images = tf.constant(case["images"])          # (n_offsets, H, W) complex
            coil_maps = tf.constant(case["coil_maps"])    # (C, H, W) complex
            magnitude = tf.constant(case["magnitude"])    # (n_offsets, H, W)
            maps_target = tf.constant(case["quantitative_maps"])       # (H, W, n_maps)
            mask = tf.constant(case["brain_mask"])        # (H, W)

            with tf.GradientTape(persistent=True) as tape:
                # simulate the undersampled acquisition with the learned mask
                atb = sampling.encode(coil_maps, images)
                recon = reconstruction(coil_maps, atb)
                magnitude_pred = tf.abs(recon)

                quant_input = quantification_input(magnitude_pred)[None]
                maps_pred = quantification(quant_input)[0] * mask[..., None]

                loss, loss_r, loss_q = jcest_loss(magnitude_pred, magnitude,
                                                  maps_pred, maps_target,
                                                  cfg.quant_weight)

            grads_sampling = tape.gradient(loss, sampling.ky)
            grads_recon = tape.gradient(loss, reconstruction_vars)
            grads_quant = tape.gradient(loss, quantification.trainable_variables)

            _apply(opt_sampling, grads_sampling, sampling.ky)
            _apply(opt_recon, grads_recon, reconstruction_vars)
            _apply(opt_quant, grads_quant, quantification.trainable_variables)

            total += float(loss)
            total_r += float(loss_r)
            total_q += float(loss_q)

        n = max(len(cases), 1)
        print("[jcest/%s] epoch %d/%d  loss=%.6f  L_r=%.6f  L_q=%.6f"
              % (cfg.reconstruction, epoch, cfg.epochs, total / n, total_r / n, total_q / n))

        # save weights (the reconstruction model contains the sampling module)
        reconstruction.save_weights(reconstruction_path)
        quantification.save_weights(_checkpoint(cfg, "quant.h5"))
        positions = {"ky_%d" % k: v.numpy() for k, v in enumerate(sampling.ky)}
        scio.savemat(_checkpoint(cfg, "sampling_positions.mat"), positions)

    return sampling, reconstruction, quantification
