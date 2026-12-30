#!/bin/bash
set -eu
cd /workspace
src=$(dirname "$(realpath "$0")")
sed -i '/# BEGIN SUBMISSION/q' model.py gaussian_diffusion.py
cat "$src/encoder.inc" >> model.py
cat "$src/denoiser.inc" >> gaussian_diffusion.py
