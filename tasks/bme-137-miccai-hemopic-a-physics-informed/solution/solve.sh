#!/bin/bash
set -eu
cd /workspace
root="$(cd "$(dirname "$0")" && pwd)"
sed -i '/^def recover_input/,$d' core/preprocessing.py
sed -i '/^def fit_scan/,$d' core/roi_fit.py
cat "$root/input.py" >> core/preprocessing.py
cat "$root/fit.py" >> core/roi_fit.py
