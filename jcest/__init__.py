# -*- coding: utf-8 -*-
"""J-CEST: joint optimisation of sampling, reconstruction and quantification
for accelerated CEST MRI.

Modules
-------
``jcest.sampling``        learnable k-space sampling (S) + encoding operator
``jcest.reconstruction``  pluggable reconstruction modules (R)
``jcest.quantification``  quantification network (Q)
``jcest.train``           two-stage training (Q pre-training, joint S/R/Q)
``jcest.predict``         inference on fully sampled test cases
"""
from .config import Config
from .sampling import SamplingModule
from .quantification import ResUNet2D

__all__ = ["Config", "SamplingModule", "ResUNet2D"]
