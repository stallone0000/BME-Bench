#!/bin/bash
set -eu
cp /solution/ct2xrays.py .
sed -i '/^# === Edit below this line ===/q' image_noise_diffusion.py
cat /controls/decoupled_or_static.py >>image_noise_diffusion.py
