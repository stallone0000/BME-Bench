#!/bin/bash
set -eu
cd /workspace
python3 /solution/repair.py
cp /solution/inverse.py .
sed -i 's/return raw.clone().*/from inverse import recover\n        return recover(calibrated(), raw, lost, field, spectrum, envelope, floor, packet, sigma)/' recorder.py
