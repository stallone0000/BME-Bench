#!/usr/bin/env bash
# Reproduce both the calibration matrix and the post-freeze validation.
set -euo pipefail
cd "$(dirname "$0")"
./matrix.sh
./run.sh build
trap './run.sh clean' EXIT
./run.sh oracle blind 161803
python3 -B report.py
