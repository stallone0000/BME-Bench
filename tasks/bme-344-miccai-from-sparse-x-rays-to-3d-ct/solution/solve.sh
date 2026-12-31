#!/bin/bash
set -eu
cd /workspace
cp /solution/ct2xrays.py .
sed -i '/^# === Edit below this line ===/q' image_noise_diffusion.py
cat /solution/image_noise_diffusion.py >>image_noise_diffusion.py
