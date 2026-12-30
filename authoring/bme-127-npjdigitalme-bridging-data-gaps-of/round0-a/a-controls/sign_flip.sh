#!/bin/bash
set -eu
cd /workspace
cp /controls/static.py dataset/replay.py
sed 's/-sensitivity.flatten/sensitivity.flatten/' /controls/encoder.py > models/replay.py
