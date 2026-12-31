#!/bin/bash
set -eu
cd /workspace
cp /solution/main.py .
cp /solution/transforms/fem.py transforms/
python3 -B smoke.py
