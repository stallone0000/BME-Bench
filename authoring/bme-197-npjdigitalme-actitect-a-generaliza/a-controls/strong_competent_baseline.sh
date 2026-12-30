#!/bin/bash
set -eu
cd /workspace/wrist
cp /controls/robust.py classical.py
sed -i '/^def calibrate(/,$d' calibration.py
sed -i '/^def restore(/,$d' resampling.py
echo 'from .classical import estimate_sensor as calibrate' >> calibration.py
echo 'from .classical import reconstruct as restore' >> resampling.py
