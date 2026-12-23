# -*- coding: utf-8 -*-
"""Reconstruction modules and their registry.

Every reconstruction method lives in its own file and subclasses
:class:`BaseReconstruction`.  The registry lets the training/prediction
scripts select a method by name (``--reconstruction unet``) and lets users
add their own method without touching the rest of the code::

    from jcest.reconstruction import register_reconstruction
    register_reconstruction("my_method", MyReconstruction)
"""
from .base import BaseReconstruction
from .sense import SENSEReconstruction
from .unet import UNetReconstruction
from .kt_sparse import KTSparseReconstruction

RECONSTRUCTIONS = {
    "unet": UNetReconstruction,
    "kt_sparse": KTSparseReconstruction,
    "sense": SENSEReconstruction,
}


def register_reconstruction(name: str, cls) -> None:
    """Register a new reconstruction class under *name*."""
    RECONSTRUCTIONS[name] = cls


def get_reconstruction(name: str, sampling, config=None, **kwargs):
    """Instantiate a registered reconstruction module by name.

    ``config`` may provide method-specific hyper-parameters (see
    :class:`jcest.config.Config`); extra keyword arguments override them.
    """
    if name not in RECONSTRUCTIONS:
        available = ", ".join(sorted(RECONSTRUCTIONS))
        raise ValueError(
            "Unknown reconstruction '%s'. Available: %s. "
            "Register your own with register_reconstruction()." % (name, available)
        )
    cls = RECONSTRUCTIONS[name]
    if config is not None:
        if name == "unet":
            kwargs.setdefault("base_channels", config.unet_base_channels)
            kwargs.setdefault("iterations", config.unet_iterations)
        elif name == "kt_sparse":
            kwargs.setdefault("iterations", config.kt_iterations)
            kwargs.setdefault("lam_temporal", config.kt_lam_temporal)
            kwargs.setdefault("lam_tv", config.kt_lam_tv)
    return cls(sampling, **kwargs)
