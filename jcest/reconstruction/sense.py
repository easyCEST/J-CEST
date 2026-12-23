# -*- coding: utf-8 -*-
"""SENSE reconstruction module (parallel-imaging R).

SENSE uses only the data-consistency step (sensitivity encoding + conjugate
gradients); there is no learned image prior.  It is the simplest ``R`` in the
framework and is used in the paper as the parallel-imaging baseline.
"""
import tensorflow as tf

from .base import BaseReconstruction


class SENSEReconstruction(BaseReconstruction):
    """Parallel-imaging (SENSE) reconstruction at the learned sampling."""

    def __init__(self, sampling, iterations: int = None, **kwargs):
        super().__init__(sampling, **kwargs)
        self.iterations = iterations

    def call(self, coil_maps, atb):
        return self.sampling.data_consistency(
            coil_maps, atb, tf.zeros_like(atb), cg_iterations=self.iterations
        )
