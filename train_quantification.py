#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pre-train the quantification module Q on fully sampled data.

Example
-------
    python train_quantification.py --data-dir data/train --epochs 100
"""
import argparse

from jcest.config import Config
from jcest.train import train_quantification


def main():
    parser = argparse.ArgumentParser(description="Pre-train the quantification module Q")
    parser.add_argument("--data-dir", default="data/train", help="directory with fully sampled .mat cases")
    parser.add_argument("--checkpoint-dir", default="checkpoint", help="directory for weights")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = Config(train_dir=args.data_dir, checkpoint_dir=args.checkpoint_dir,
                 epochs=args.epochs, lr=args.lr, seed=args.seed)
    train_quantification(cfg)

if __name__ == "__main__":
    main()
