#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$0")/mr3d.py" mrtk/recon/
sed -i '/^    valid = (/,/^    )/d
s/(z_idx \* H + y_idx) \* W + x_idx/(x_idx * H + y_idx) * W + z_idx/
s/mask = valid .*/mask = ((x_idx >= 0) \& (x_idx < D) \& (y_idx >= 0) \& (y_idx < H) \& (z_idx >= 0) \& (z_idx < W))/' mrtk/math/rigid_transform.py
