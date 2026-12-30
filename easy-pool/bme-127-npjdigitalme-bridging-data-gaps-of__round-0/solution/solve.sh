#!/bin/bash
set -eu
cd /workspace
src=$(dirname "$(realpath "$0")")
cp "$src/encoder.py" models/replay.py
cp "$src/sampler.py" dataset/replay.py
