#!/bin/bash
set -eu
# Estimate the pickup once from available-pair PCA. Keep joint clock and
# range inference, contact smoothing, source estimation and propagation.
sed -i '/# Editable receiver starts here/q' circuit.py
sed '/^        # Fit electrode-specific/,/^        G,b,cross,obs,energy = project(fields,w)/c\        G,b,cross,obs,energy = project(fields,w)' /solution/receiver.inc >> circuit.py
