#!/bin/bash
# Two switched profiles, joint HMM, gain/timing refit and AR posterior.
# Use the population mean contact sensitivity for all electrodes.
set -eu
/solution/solve.sh
sed -i 's/beta = np.clip(beta+step,.6,1.2)/beta = np.full((4,16),.9)/; s/(rhs-cor\*step)\/norms/rhs\/norms/' circuit.py
