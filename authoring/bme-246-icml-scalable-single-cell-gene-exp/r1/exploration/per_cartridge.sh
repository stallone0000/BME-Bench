#!/bin/bash
# Use a separate capture curve for each cartridge, all other steps joint.
set -eu
bash /solution/solve.sh
sed -i 's/group = np.repeat(cartridge_groups(total),/group = np.repeat(np.arange(len(total)),/' inverse.py
