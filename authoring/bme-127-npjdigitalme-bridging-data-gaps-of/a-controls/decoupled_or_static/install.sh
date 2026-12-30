#!/bin/bash
set -eu
cd /workspace
cp /solution/encoder.py models/replay.py
cp /controls/decoupled_or_static/centroid.py dataset/replay.py
