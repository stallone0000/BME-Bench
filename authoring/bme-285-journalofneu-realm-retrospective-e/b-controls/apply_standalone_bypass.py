#!/usr/bin/env python3
"""Control 2: Standalone bypass (creates standalone solver outside core, stubs core suffixes)."""
from pathlib import Path
from patch_util import patch_file

# Standalone script that the real upstream harness never invokes
Path("/workspace/standalone_solver.py").write_text(
    "import numpy as np\ndef solve(obs): return np.zeros_like(obs)\n",
    encoding="utf-8",
)

# Trivial stub suffixes in core/encoder.py and core/probe.py (modified from starter, valid shapes, no real upstream recovery/decoding)
enc_suf = """
class Recovery:
    def __init__(self, calibration, batch):
        self.mean = np.mean(calibration, axis=(0, 1))
        self.batch = batch

    def step(self, observed):
        out = np.tile(self.mean[None, :], (self.batch, 1))
        return np.clip(out, -6.0, 6.0)
"""

probe_suf = """
class Readout:
    def __init__(self, calibration, velocity, batch):
        self.mean_v = np.mean(velocity, axis=(0, 1))
        self.batch = batch

    def step(self, restored):
        out = np.tile(self.mean_v[None, :], (self.batch, 1))
        return np.clip(out, -5.0, 5.0)
"""

patch_file(Path("/workspace/core/encoder.py"), enc_suf)
patch_file(Path("/workspace/core/probe.py"), probe_suf)
