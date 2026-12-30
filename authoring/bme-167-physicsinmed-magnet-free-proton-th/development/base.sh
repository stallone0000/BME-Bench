#!/bin/bash
set -eu
cd /workspace
for pair in 'TimeCalculation/SVB.py /solution/timing.inc' 'Simulations/SimuPT.py /solution/transport.inc' "WeightOptimisation/Optimisation.py /private/a-controls/$1.inc"; do
    set -- $pair
    sed -i '/^        raise NotImplementedError/,$d' "$1"
    cat "$2" >> "$1"
done
