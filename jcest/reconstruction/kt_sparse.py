# -*- coding: utf-8 -*-
"""k-t sparse reconstruction module (compressed-sensing R).

The reconstruction alternates a data-consistency step with sparsity
regularisation, solved with fast composite splitting (FCSA):

* prior 1 - temporal-Fourier sparsity along the frequency-offset axis;
* prior 2 - spatio-temporal total variation;
* FISTA acceleration for the split problem.

All operations are plain TensorFlow, so gradients reach the sampling
positions exactly as in the other reconstruction modules.
"""
import tensorflow as tf

from ..utils import soft_threshold
from .base import BaseReconstruction


def _fft_time(x):
    """Orthonormal FFT along the offset (time) axis of (n_off, H, W)."""
    n_off, h, w = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
    flat = tf.reshape(tf.transpose(x, [1, 2, 0]), [-1, n_off])
    transformed = tf.signal.fft(flat) / tf.sqrt(tf.cast(n_off, tf.complex64))
    return tf.transpose(tf.reshape(transformed, [h, w, n_off]), [2, 0, 1])


def _ifft_time(x):
    """Inverse of :func:`_fft_time`."""
    n_off, h, w = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
    flat = tf.reshape(tf.transpose(x, [1, 2, 0]), [-1, n_off])
    transformed = tf.signal.ifft(flat) * tf.sqrt(tf.cast(n_off, tf.complex64))
    return tf.transpose(tf.reshape(transformed, [h, w, n_off]), [2, 0, 1])


def _diff(x, axis):
    """Forward difference along *axis* (length reduced by one)."""
    n = tf.shape(x)[axis]
    hi = tf.gather(x, tf.range(1, n), axis=axis)
    lo = tf.gather(x, tf.range(0, n - 1), axis=axis)
    return hi - lo


def _diff_adjoint(x, axis):
    """Adjoint of :func:`_diff`."""
    n = tf.shape(x)[axis]
    first = tf.gather(x, [0], axis=axis)
    last = tf.gather(x, [n - 1], axis=axis)
    mid = tf.gather(x, tf.range(0, n - 1), axis=axis) - tf.gather(x, tf.range(1, n), axis=axis)
    return tf.concat([-first, mid, last], axis=axis)


def _tv_gradient(x):
    """Sub-gradient of the 3-D TV term (temporal + 2 spatial directions)."""
    def unit(g):
        magnitude = tf.abs(g)
        return g / tf.cast(tf.maximum(magnitude, 1e-8), g.dtype)

    return (_diff_adjoint(unit(_diff(x, 0)), 0)
            + _diff_adjoint(unit(_diff(x, 1)), 1)
            + _diff_adjoint(unit(_diff(x, 2)), 2))


class KTSparseReconstruction(BaseReconstruction):
    """k-t sparse SENSE reconstruction with FCSA (see module docstring)."""

    def __init__(self, sampling, iterations: int = 30, lam_temporal: float = 5e-3,
                 lam_tv: float = 1e-3, power_iterations: int = 6, **kwargs):
        super().__init__(sampling, **kwargs)
        self.iterations = int(iterations)
        self.lam_temporal = float(lam_temporal)
        self.lam_tv = float(lam_tv)
        self.power_iterations = int(power_iterations)

    def _ah_a(self, coil_maps, image):
        """A^H A (C x) for all offsets."""
        return tf.stack([
            self.sampling.normal(coil_maps, image[k], k) for k in range(self.sampling.n_offsets)
        ], axis=0)

    def _step_size(self, coil_maps, atb):
        """0.98 / ||A^H A|| by power iteration (computed once per call)."""
        shape = tf.shape(atb)
        v = tf.complex(tf.ones(shape, tf.float32), tf.zeros(shape, tf.float32))
        norm = tf.sqrt(tf.reduce_sum(tf.abs(v) ** 2) + 1e-12)
        v = v / tf.cast(norm, tf.complex64)
        eigenvalue = tf.constant(1.0)
        for _ in range(self.power_iterations):
            w = self._ah_a(coil_maps, v)
            norm = tf.sqrt(tf.reduce_sum(tf.abs(w) ** 2) + 1e-12)
            eigenvalue = norm
            v = w / tf.cast(norm, tf.complex64)
        return tf.cast(0.98 / tf.cast(eigenvalue, tf.float32), tf.float32)

    def call(self, coil_maps, atb):
        tau = self._step_size(coil_maps, atb)
        tau_complex = tf.cast(tau, tf.complex64)
        threshold_t = tau * self.lam_temporal
        threshold_tv = tf.cast(tau * self.lam_tv, tf.complex64)

        x = atb
        x_prev = x
        momentum = tf.constant(1.0)

        for _ in range(self.iterations):
            # data-consistency gradient step: x - tau * (A^H A x - atb)
            residual = self._ah_a(coil_maps, x) - atb
            z = x - tau_complex * residual
            # prior 1: exact proximal operator of the temporal-Fourier sparsity
            x_temporal = _ifft_time(soft_threshold(_fft_time(z), threshold_t))
            # prior 2: one TV sub-gradient step
            x_tv = z - tau_complex * threshold_tv * _tv_gradient(z)
            # FCSA average + FISTA momentum
            x_new = 0.5 * (x_temporal + x_tv)
            momentum_new = 0.5 * (1.0 + tf.sqrt(1.0 + 4.0 * momentum * momentum))
            x_prev = x_new + tf.cast((momentum - 1.0) / momentum_new, tf.complex64) * (x_new - x_prev)
            x, momentum = x_new, momentum_new

        return x
