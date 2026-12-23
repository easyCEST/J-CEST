# -*- coding: utf-8 -*-
"""Learning of the k-space sampling pattern and the differentiable encoding
operator.

The sampling module holds one trainable ky position per acquired k-space
line and frequency offset.  It provides

* :meth:`encode`          - simulate the acquired data ``A^H A (C x)``;
* :meth:`data_consistency` - solve ``min_x ||A C x - d||^2 + lam ||x - z||^2``
  with conjugate gradients, which is the data-fidelity step used by every
  reconstruction method.

Any reconstruction module (see :mod:`jcest.reconstruction`) receives the
coil sensitivity maps and the adjoint of the acquired data (``atb``) and
uses :meth:`data_consistency` for its data-fidelity step.  The gradients of
the loss therefore reach the sampling positions through the reconstruction
modules, which is what makes quantification-driven sampling possible.
"""
import numpy as np
import tensorflow as tf


def dtft_matrix(positions: tf.Tensor, n_phase: int):
    """Differentiable Fourier encoding/decoding matrices for ky positions.

    ``A[m, n] = exp(-2j*pi*(m - 1/2)*(n - N/2)) / sqrt(N)`` where ``m`` is a
    sampling position in [0, 1] (fraction of the phase-encoding FOV) and
    ``n`` runs over the phase-encoding grid.

    Returns ``(A, A^H)`` with shapes ``(M, N)`` and ``(N, M)``.
    """
    m = tf.cast(positions, tf.complex64)                     # (M, 1)
    n = tf.cast(tf.range(n_phase), tf.complex64)             # (N,)
    j2pi = tf.constant(1j * 2.0 * np.pi, dtype=tf.complex64)
    scale = tf.constant(1.0 / np.sqrt(float(n_phase)), dtype=tf.complex64)
    A = tf.exp(-j2pi * (m - 0.5) * (n - float(n_phase) / 2.0)) * scale
    return A, tf.transpose(A, conjugate=True)


def initial_positions_from_mask(mask: np.ndarray, n_phase: int = None):
    """Convert a binary mask ``(n_phase, n_offsets)`` into initial ky positions.

    The mask is the initial (uniform or random) sampling pattern used before
    optimisation.  Each column k becomes a list of positions in [0, 1].
    """
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = np.squeeze(mask)
    if n_phase is None:
        n_phase = mask.shape[0]
    positions = []
    for k in range(mask.shape[1]):
        idx = np.where(mask[:, k])[0].astype(np.float32)
        positions.append(idx[:, None] / float(n_phase))
    return positions


def load_initial_mask(path: str, n_phase: int = None):
    """Load the initial sampling mask from a .mat file (key ``initial_mask``)."""
    import scipy.io as scio

    mat = scio.loadmat(path)
    if "initial_mask" in mat:
        mask = mat["initial_mask"]
    else:  # first non-metadata array
        keys = [k for k in mat if not k.startswith("__")]
        mask = mat[keys[0]]
    return initial_positions_from_mask(mask, n_phase)


class SamplingModule(tf.keras.Model):
    """Learnable per-offset ky positions and the associated encoding operator.

    Parameters
    ----------
    positions : list of arrays
        Initial ky positions, one ``(M_k, 1)`` array per frequency offset.
    n_phase : int
        Phase-encoding matrix size (112 in the paper).
    cg_iterations : int
        Conjugate-gradient iterations for the data-consistency solve.
    cg_lambda : float
        Tikhonov weight of the data-consistency step.
    """

    def __init__(self, positions, n_phase: int, cg_iterations: int = 10,
                 cg_lambda: float = 0.05, cg_tolerance: float = 1e-10, **kwargs):
        super().__init__(**kwargs)
        self.n_phase = int(n_phase)
        self.n_offsets = len(positions)
        self.cg_iterations = int(cg_iterations)
        self.cg_lambda = float(cg_lambda)
        self.cg_tolerance = float(cg_tolerance)
        self.ky = [
            tf.Variable(
                np.asarray(p, dtype=np.float32).reshape(-1, 1),
                trainable=True,
                name="ky_%d" % k,
                constraint=lambda x: tf.clip_by_value(x, 0.0, 1.0),
            )
            for k, p in enumerate(positions)
        ]

    # ------------------------------------------------------------------
    # encoding operator
    # ------------------------------------------------------------------
    def operator(self, offset: int):
        """Return the DTFT matrix ``A`` and its adjoint for one offset."""
        return dtft_matrix(self.ky[offset], self.n_phase)

    def _forward(self, coil_maps: tf.Tensor, image: tf.Tensor, offset: int):
        """Coil-wise encoding: (H, W) -> (C, H, M)."""
        A, _ = self.operator(offset)
        coil = coil_maps * image[tf.newaxis, :, :]
        return tf.matmul(coil, tf.transpose(A))

    def _adjoint(self, coil_maps: tf.Tensor, kspace: tf.Tensor, offset: int):
        """Coil combination and adjoint encoding: (C, H, M) -> (H, W)."""
        _, At = self.operator(offset)
        coil = tf.matmul(kspace, tf.transpose(At))
        return tf.reduce_sum(tf.math.conj(coil_maps) * coil, axis=0)

    def normal(self, coil_maps: tf.Tensor, image: tf.Tensor, offset: int) -> tf.Tensor:
        """Apply the normal operator ``A^H A (C x)`` for one offset."""
        return self._adjoint(coil_maps, self._forward(coil_maps, image, offset), offset)

    def encode(self, coil_maps: tf.Tensor, images: tf.Tensor) -> tf.Tensor:
        """Simulate the acquired data ``A^H A (C x)`` for all offsets.

        ``images`` has shape ``(n_offsets, H, W)``; the result has the same
        shape and is the right-hand side of the data-consistency problem.
        """
        atb = []
        for k in range(self.n_offsets):
            kspace = self._forward(coil_maps, images[k], k)
            atb.append(self._adjoint(coil_maps, kspace, k))
        return tf.stack(atb, axis=0)

    # ------------------------------------------------------------------
    # data consistency
    # ------------------------------------------------------------------
    def _normal_operator(self, coil_maps, image, offset, lam):
        return (self._adjoint(coil_maps, self._forward(coil_maps, image, offset), offset)
                + tf.cast(lam, image.dtype) * image)

    def _cg(self, coil_maps, rhs, offset, lam, iterations):
        """Conjugate-gradient solve of ``(A^H A + lam I) x = rhs``."""
        x = tf.zeros_like(rhs)
        r = rhs
        p = r
        rs = tf.reduce_sum(tf.abs(r) ** 2)
        for _ in range(iterations):
            Ap = self._normal_operator(coil_maps, p, offset, lam)
            denom = tf.reduce_sum(tf.math.real(tf.math.conj(p) * Ap)) + 1e-12
            alpha = tf.cast(rs / denom, tf.complex64)
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = tf.reduce_sum(tf.abs(r) ** 2)
            beta = tf.cast(rs_new / (rs + 1e-12), tf.complex64)
            p = r + beta * p
            rs = rs_new
        return x

    def data_consistency(self, coil_maps: tf.Tensor, atb: tf.Tensor,
                         image: tf.Tensor, lam: float = None,
                         cg_iterations: int = None) -> tf.Tensor:
        """Data-fidelity step: ``min_x ||A C x - d||^2 + lam ||x - image||^2``.

        Solved exactly (up to ``cg_iterations``) for every offset.
        """
        lam = self.cg_lambda if lam is None else lam
        iterations = self.cg_iterations if cg_iterations is None else cg_iterations
        rhs = atb + tf.cast(lam, atb.dtype) * image
        reconstructed = [
            self._cg(coil_maps, rhs[k], k, lam, iterations)
            for k in range(self.n_offsets)
        ]
        return tf.stack(reconstructed, axis=0)
