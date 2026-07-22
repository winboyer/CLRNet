#!/usr/bin/env python3
"""
GPU-aware launcher for CLRNet training.

This script is a drop-in replacement for main.py. It parses --gpus and sets
CUDA_VISIBLE_DEVICES BEFORE PyTorch is imported, fixing the GPU binding issue
in PyTorch 1.x where device enumeration is cached at import time.

Usage:
    python run.py configs/clrnet/clr_mvitv2_tusimple.py --gpus 1
    python run.py configs/clrnet/clr_resnet34_tusimple.py --gpus 1
    python run.py configs/clrnet/clr_mvitv2_tusimple.py --gpus 0 1 2
"""

import os
import sys
import argparse

# ---------------------------------------------------------------------------
# Step 1: Parse ALL CLI arguments BEFORE any CUDA/torch import
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work_dirs',
                        type=str,
                        default=None,
                        help='work dirs')
    parser.add_argument('--load_from',
                        default=None,
                        help='the checkpoint file to load from')
    parser.add_argument('--resume_from',
                        default=None,
                        help='the checkpoint file to resume from')
    parser.add_argument('--finetune_from',
                        default=None,
                        help='the checkpoint file to resume from')
    parser.add_argument('--view',
                        action='store_true',
                        help='whether to view')
    parser.add_argument('--validate',
                        action='store_true',
                        help='whether to evaluate the checkpoint during training')
    parser.add_argument('--test',
                        action='store_true',
                        help='whether to test the checkpoint on testing set')
    parser.add_argument('--gpus', nargs='+', type=int, default=[0])
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    args = parser.parse_args()
    return args


args = parse_args()

# ---------------------------------------------------------------------------
# Step 2: Set CUDA_VISIBLE_DEVICES BEFORE PyTorch ever sees the system
# ---------------------------------------------------------------------------
os.environ["CUDA_VISIBLE_DEVICES"] = ','.join(
    str(gpu) for gpu in args.gpus)

# ---------------------------------------------------------------------------
# Step 3: Now safe to import PyTorch — it only sees the GPU(s) listed above
# ---------------------------------------------------------------------------
import cv2
import torch
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import numpy as np
import random
from clrnet.utils.config import Config
from clrnet.engine.runner import Runner
from clrnet.datasets import build_dataloader

# ---------------------------------------------------------------------------
# Step 4: Main training / validation / testing logic (identical to main.py)
# ---------------------------------------------------------------------------

def main():
    cfg = Config.fromfile(args.config)
    cfg.gpus = len(args.gpus)

    cfg.load_from = args.load_from
    cfg.resume_from = args.resume_from
    cfg.finetune_from = args.finetune_from
    cfg.view = args.view
    cfg.seed = args.seed

    cfg.work_dirs = args.work_dirs if args.work_dirs else cfg.work_dirs

    cudnn.benchmark = True

    runner = Runner(cfg)

    if args.validate:
        runner.validate()
    elif args.test:
        runner.test()
    else:
        runner.train()


if __name__ == '__main__':
    main()