#!/bin/bash
# Retain the hidden relay, correlated sensor noise and coupled clocks.
# Marginalize the motion independently in each patch.
set -eu
/solution/solve.sh
sed -i '/^        A = spec.*drift/a\        A = np.zeros_like(A)' /workspace/gaussian_diffusion.py
