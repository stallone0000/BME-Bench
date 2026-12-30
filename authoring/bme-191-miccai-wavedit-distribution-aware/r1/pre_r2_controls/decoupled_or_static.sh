#!/bin/bash
set -eu
bash /solution/solve.sh
# Exact same solver, with the estimator operating open-loop.
sed -i 's/probe(t, parity(x), h.clamp(0, 1))/probe(t, parity(x))/' sampling.py
