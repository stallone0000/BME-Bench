#!/bin/bash
set -eu
cd /workspace
cp /controls/encoder.py models/replay.py
sed 's/return weights$/return np.array([1.0\/(domain==d).sum() for d in domain])/' /controls/static.py > dataset/replay.py
