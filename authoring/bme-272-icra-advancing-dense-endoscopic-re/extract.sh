#!/bin/bash
set -eu
cd "$(dirname "$0")"
e="../../tasks/$(basename "$PWD")/environment"
{
echo '"""Camera, ray, surfel and rigid transform operators. CPU edition."""
from types import SimpleNamespace as Camera
import torch
import torch.nn.functional as F
'
sed -n '/^def setup_camera/,/    return cam/p' upstream-repo/utils/recon_helpers.py
echo
sed -n '/^def depths_to_points/,$p' upstream-repo/utils/point_utils.py
echo
echo
sed -n '24,43p' upstream-repo/utils/slam_external.py
sed -n '238,274p' upstream-repo/utils/slam_helpers.py
} | sed -E 's/\.cuda\(\)//g;s/cuda/cpu/g;/Image.fromarray/d;s/[[:space:]]+$//' > "$e/geometry.py"
