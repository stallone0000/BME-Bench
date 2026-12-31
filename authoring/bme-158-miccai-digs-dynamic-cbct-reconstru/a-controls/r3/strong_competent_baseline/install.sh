#!/bin/bash
set -eu
# Use the complete live calibration and exact FFD.
bash /solution/solve.sh
cp /control/reconstruct.py cbct4d/reconstruct.py
