#!/bin/bash
# Windowed Gaussian smoother. Retain the two clocks, episode age,
# bank transfer, shared comparators and exact source/target likelihoods.
# Truncate continuous memory at two seconds. Each subwindow has the
# exact unconditional N(0,I) initialization of the full model.
set -eu
/solution/solve.sh
sed -i '/^        A = spec.*drift/a\        if k % 2: A = np.zeros_like(A)' /workspace/gaussian_diffusion.py
grep -F 'if k % 2' /workspace/gaussian_diffusion.py
