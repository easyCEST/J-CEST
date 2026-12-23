# -*- coding: utf-8 -*-
"""J-CEST loss: image fidelity term + quantification term.

``L = L_r + mu * L_q`` where ``L_r`` is the MSE between the reconstructed
saturation images and the fully sampled reference, and ``L_q`` is the MSE
between the quantified maps and the reference maps.  ``mu`` is the
loss-balancing weight (``Config.quant_weight``).
"""
import tensorflow as tf


def jcest_loss(magnitude, magnitude_target, maps, maps_target, quant_weight: float = 1.0):
    """Compute the J-CEST training loss for one case.

    Parameters
    ----------
    magnitude : (n_offsets, H, W) float
        Reconstructed saturation images.
    magnitude_target : (n_offsets, H, W) float
        Fully sampled reference saturation images.
    maps : (H, W, n_maps) float
        Quantified maps.
    maps_target : (H, W, n_maps) float
        Reference maps (already masked).
    quant_weight : float
        ``mu``, balancing the two terms.
    """
    loss_r = tf.reduce_mean(tf.square(tf.cast(magnitude, tf.float32)
                                      - tf.cast(magnitude_target, tf.float32)))
    loss_q = tf.reduce_mean(tf.square(tf.cast(maps, tf.float32)
                                      - tf.cast(maps_target, tf.float32)))
    return loss_r + quant_weight * loss_q, loss_r, loss_q
