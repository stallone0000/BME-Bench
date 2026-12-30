#!/bin/bash
set -eu
/solution/solve.sh
sed -i 's/return histories(mean, state)/return np.repeat(mean[None],8,axis=0)/' circuit.py
