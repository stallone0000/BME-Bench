#!/bin/bash
set -eu
cd /workspace
base=$(dirname "$(realpath "$0")")
sed -i '/^    def fit(/,$d' electrophysiology_functions.py
sed -i '/^    def predict(/,$d;/^    def kernels(/,$d' ecg_functions.py
cat "$base/inverse.inc" >> electrophysiology_functions.py
cat "$base/projection.inc" >> ecg_functions.py
