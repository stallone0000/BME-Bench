#!/usr/bin/env bash
# Control 6: Oracle restore + point-estimate propagation (verifies uncertainty propagation is binding)
set -euo pipefail
bash /solution/solve.sh
sed -i 's/return histories(mean, state)/return np.repeat(mean[None],8,axis=0)/' /workspace/circuit.py
