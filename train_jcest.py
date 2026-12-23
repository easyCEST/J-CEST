#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Jointly train J-CEST (sampling S, reconstruction R, quantification Q).

A pre-trained quantification network (``checkpoint/quant.h5``) is loaded
when present - run ``train_quantification.py`` first.

Examples
--------
    python train_jcest.py --reconstruction unet
    python train_jcest.py --reconstruction kt_sparse --epochs 100
    python train_jcest.py --reconstruction sense
"""
import argparse

from jcest.config import Config
from jcest.train import train_jcest


def main():
    parser = argparse.ArgumentParser(description="Joint training of J-CEST")
    parser.add_argument("--data-dir", default="data/train", help="directory with .mat cases")
    parser.add_argument("--checkpoint-dir", default="checkpoint", help="directory for weights")
    parser.add_argument("--initial-mask", default="data/initial_mask.mat", help=".mat file with the initial sampling mask")
    parser.add_argument("--reconstruction", default="unet", choices=["unet", "kt_sparse", "sense"],
                        help="reconstruction module (see jcest/reconstruction)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate of the reconstruction network")
    parser.add_argument("--lr-sampling", type=float, default=1e-3, help="learning rate of the sampling positions")
    parser.add_argument("--lr-quant", type=float, default=1e-5, help="learning rate of Q")
    parser.add_argument("--quant-weight", type=float, default=1.0, help="mu in L = L_r + mu * L_q")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = Config(
        train_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        initial_mask=args.initial_mask,
        reconstruction=args.reconstruction,
        epochs=args.epochs,
        lr=args.lr,
        lr_sampling=args.lr_sampling,
        lr_quant=args.lr_quant,
        quant_weight=args.quant_weight,
        seed=args.seed,
    )
    train_jcest(cfg)

if __name__ == "__main__":
    main()
