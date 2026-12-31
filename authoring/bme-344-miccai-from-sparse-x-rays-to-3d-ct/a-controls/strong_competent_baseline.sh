#!/bin/bash
set -eu
cp /solution/ct2xrays.py .
sed -i '/^# === Edit below this line ===/q' image_noise_diffusion.py
cat /controls/strong_competent_baseline.py >>image_noise_diffusion.py
