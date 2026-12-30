#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd /workspace
install_method() {
    sed -i '/^        raise NotImplementedError/,$d' "$1"
    cat "$here/$2.inc" >> "$1"
}
install_method TimeCalculation/SVB.py timing
install_method Simulations/SimuPT.py transport
install_method WeightOptimisation/Optimisation.py fit
