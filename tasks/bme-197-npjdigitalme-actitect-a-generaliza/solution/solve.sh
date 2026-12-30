#!/bin/bash
set -eu
cd /workspace/wrist
sed -i '/^def calibrate(/,$d' calibration.py
sed -i '/^def restore(/,$d' resampling.py
cat /solution/sphere.py >> calibration.py
cat /solution/recover.py >> resampling.py
