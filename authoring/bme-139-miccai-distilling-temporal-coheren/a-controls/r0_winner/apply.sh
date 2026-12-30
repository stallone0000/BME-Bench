#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
cd /workspace
cp "$here/ultrasound_flow.py" src/utils/ultrasound_flow.py
cp "$here/train.py" src/train.py
