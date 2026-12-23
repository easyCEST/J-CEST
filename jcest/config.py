# -*- coding: utf-8 -*-
"""Configuration for J-CEST training and inference."""
from dataclasses import dataclass, asdict, field
from typing import Tuple
import json


# Indices (0-based) of the 20 offsets used in the paper, selected from the
# 33 offsets acquired by the CEST sequence.  The 20 offsets span the
# metabolite-relevant part of the z-spectrum (amine, NOE and the +/-3.5 ppm
# reference offsets).
OFFSET_INDICES: Tuple[int, ...] = (
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 18, 21, 23, 26, 28, 29, 30, 31
)


@dataclass
class Config:
    """All hyper-parameters of J-CEST in one place."""

    # ---- paths ---------------------------------------------------------
    data_dir: str = "data"
    train_dir: str = "data/train"
    test_dir: str = "data/test"
    checkpoint_dir: str = "checkpoint"
    initial_mask: str = "data/initial_mask.mat"

    # ---- acquisition ---------------------------------------------------
    n_offsets: int = 20
    offset_indices: Tuple[int, ...] = OFFSET_INDICES
    n_phase: int = 112          # phase-encoding matrix size
    n_readout: int = 128        # readout samples
    n_maps: int = 6             # number of quantitative maps produced by Q

    # ---- reconstruction ------------------------------------------------
    reconstruction: str = "unet"    # "unet", "kt_sparse" or "sense"
    unet_base_channels: int = 16
    unet_iterations: int = 1        # unrolled data-consistency iterations
    cg_iterations: int = 10         # CG iterations inside the DC layer
    cg_lambda: float = 0.05         # DC step-size / Tikhonov weight
    kt_iterations: int = 30         # FCSA iterations (kt_sparse only)
    kt_lam_temporal: float = 5e-3   # temporal FFT sparsity weight (kt_sparse)
    kt_lam_tv: float = 1e-3         # spatio-temporal TV weight (kt_sparse)

    # ---- quantification ------------------------------------------------
    quant_base_channels: int = 32

    # ---- loss ----------------------------------------------------------
    quant_weight: float = 1.0       # mu in L = L_r + mu * L_q

    # ---- training ------------------------------------------------------
    epochs: int = 100
    lr: float = 1e-3                # reconstruction network
    lr_sampling: float = 1e-3       # sampling positions
    lr_quant: float = 1e-5          # quantification network (fine-tuning)
    seed: int = 42

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            return cls(**json.load(f))
