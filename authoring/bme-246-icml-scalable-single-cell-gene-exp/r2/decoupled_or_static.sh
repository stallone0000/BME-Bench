#!/bin/bash
# Full paired spatial inference with field-wide spike-shrunk gene calibration.
set -eu
bash /solution/solve.sh
sed -i 's/group = np.repeat(cartridge_groups(total), pairs.shape\[1\]\*2)/group = np.zeros(n, dtype=int)/' inverse.py
