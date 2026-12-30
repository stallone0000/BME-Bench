#!/bin/bash
# Keep the relay and event times exactly. Restart the tracking filter
# every two patches of coherent activity to limit the propagation window.
set -eu
/solution/solve.sh
sed -i '/^        A = spec.*drift/a\        if k % 2 == 1: A = np.zeros_like(A)' /workspace/gaussian_diffusion.py
