#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run inference with a trained J-CEST model.

Example
-------
    python predict.py --data-dir data/test --checkpoint-dir checkpoint \
        --reconstruction unet --output-dir checkpoint/predictions
"""
import argparse

from jcest.config import Config
from jcest.predict import predict


def main():
    parser = argparse.ArgumentParser(description="J-CEST inference")
    parser.add_argument("--data-dir", default="data/test", help="directory with .mat test cases")
    parser.add_argument("--checkpoint-dir", default="checkpoint", help="directory with trained weights")
    parser.add_argument("--initial-mask", default="data/initial_mask.mat", help=".mat file with the initial sampling mask")
    parser.add_argument("--reconstruction", default="unet", choices=["unet", "kt_sparse", "sense"])
    parser.add_argument("--output-dir", default=None, help="output directory (default: checkpoint/predictions)")
    args = parser.parse_args()

    cfg = Config(
        test_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        initial_mask=args.initial_mask,
        reconstruction=args.reconstruction,
    )
    predict(cfg, output_dir=args.output_dir)

if __name__ == "__main__":
    main()
