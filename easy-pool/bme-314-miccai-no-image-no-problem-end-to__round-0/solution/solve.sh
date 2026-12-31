#!/bin/bash
set -eu

dir=$(cd "$(dirname "$0")" && pwd)
cd /workspace
sed -i '/^from operators import fft2c_mri/,$d' encoder.py
sed -i '/^def encode(/,$d' encoder.py
cat "$dir/fit.py" >> encoder.py
cp "$dir/readout.py" heads.py
