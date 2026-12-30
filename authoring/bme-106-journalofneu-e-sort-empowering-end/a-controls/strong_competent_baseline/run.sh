#!/bin/bash
set -euo pipefail
cd /workspace
pieces="$(dirname "$(realpath "$0")")"
sed -i '/^    # EDIT BELOW/,$ { /# EDIT BELOW/!d; }' dataset.py model.py
cat "$pieces/calibration" >>dataset.py
cat "$pieces/readout" >>model.py
