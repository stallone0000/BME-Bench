#!/bin/bash
set -eu
# Full calibrated dynamic fit, export field through an independent spline library.
bash /solution/solve.sh
cp /control/spline.py cbct4d/standalone.py
sed -i '/^def evaluate_deformation(/,/^def main()/s/^    ffd = FFD(/    from cbct4d.standalone import Spline\n    ffd = Spline(/' cbct4d/reconstruct.py
