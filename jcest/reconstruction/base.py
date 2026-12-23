# -*- coding: utf-8 -*-
"""Base class for reconstruction modules.

A reconstruction module is a differentiable function that maps the
(undersampled) k-space data to saturation images.  It is the ``R`` in
J-CEST: the sampling module ``S`` provides the encoding operator and the
data-consistency step, the reconstruction module defines how the image is
formed from the acquired data, and the quantification module ``Q`` turns
the saturation images into metabolic maps.

To plug in a new reconstruction method, subclass :class:`BaseReconstruction`
and register it::

    from jcest.reconstruction import BaseReconstruction, register_reconstruction
    from jcest import sampling as jcest_sampling

    class MyReconstruction(BaseReconstruction):
        def call(self, coil_maps, atb):
            x = self.sampling.data_consistency(coil_maps, atb,
                                               tf.zeros_like(atb))
            ...  # your reconstruction
            return x            # complex (n_offsets, H, W)

    register_reconstruction("my_method", MyReconstruction)

and select it with ``--reconstruction my_method``.
"""
import tensorflow as tf


class BaseReconstruction(tf.keras.Model):
    """Base class for all reconstruction modules."""

    def __init__(self, sampling, **kwargs):
        super().__init__(**kwargs)
        self.sampling = sampling

    def call(self, coil_maps: tf.Tensor, atb: tf.Tensor):
        """Reconstruct saturation images.

        Parameters
        ----------
        coil_maps : (C, H, W) complex
            Coil sensitivity maps.
        atb : (n_offsets, H, W) complex
            Adjoint of the acquired data, ``A^H A (C x)``.

        Returns
        -------
        (n_offsets, H, W) complex
            Reconstructed saturation images for all frequency offsets.
        """
        raise NotImplementedError("Subclasses must implement `call`.")
