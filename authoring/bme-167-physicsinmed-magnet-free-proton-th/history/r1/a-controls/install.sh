#!/bin/bash
set -eu
cd /workspace
for pair in 'TimeCalculation/SVB.py /private/a-controls/timing.inc' 'Simulations/SimuPT.py /private/a-controls/transport.inc' "WeightOptimisation/Optimisation.py /private/a-controls/$1.inc"; do
    set -- $pair
    sed -i '/^        raise NotImplementedError/,$d' "$1"
    cat "$2" >> "$1"
done
