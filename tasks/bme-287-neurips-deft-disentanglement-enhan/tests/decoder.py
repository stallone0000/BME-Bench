"""Isolated process executing the unmodified fixed GaussianBranchDisentangler.decode()."""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from fixed_model import GaussianBranchDisentangler  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    grid = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(args.in_dir, "grid.npy")), dtype=np.float32))
    prior = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(args.in_dir, "prior.npy")), dtype=np.float32))
    logp = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(args.in_dir, "logp.npy")), dtype=np.float32))

    torch.manual_seed(0)
    decoder = GaussianBranchDisentangler(6, num_transition_components=2, remove_gate_init=6).eval()
    with torch.no_grad():
        c_hat, s_hat = decoder.decode(grid, prior, logp)

    np.save(os.path.join(args.out_dir, "c_hat.npy"), np.ascontiguousarray(c_hat.detach().cpu().numpy(), dtype=np.float32))
    np.save(os.path.join(args.out_dir, "s_hat.npy"), np.ascontiguousarray(s_hat.detach().cpu().numpy(), dtype=np.float32))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
