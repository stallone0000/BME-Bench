#!/bin/bash
set -eu
bash /solution/solve.sh
# Fit one gain per channel and a shared offset. No spatial correction.
sed -i 's/field\[:, 1:\] @ p\[15:20\]/np.zeros(len(field))/; /J\[21:26,1:\]/d' tracking.py
