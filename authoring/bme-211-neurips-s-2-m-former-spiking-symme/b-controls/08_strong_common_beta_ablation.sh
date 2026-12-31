#!/usr/bin/env bash
# Control 8: Ultra-strong ablation (oracle using population-mean beta=0.9 instead of per-electrode beta)
set -euo pipefail
bash /solution/solve.sh
sed -i 's/beta = np.clip(beta+step,.6,1.2)/beta = np.full((4,16),.9)/; s/(rhs-cor\*step)\/norms/rhs\/norms/' /workspace/circuit.py
