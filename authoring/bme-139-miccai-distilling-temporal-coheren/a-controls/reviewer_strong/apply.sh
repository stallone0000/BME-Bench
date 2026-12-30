#!/bin/bash
set -eu
cd /workspace
here=$(dirname "$(realpath "$0")")
cp "$here/motion.py" src/utils/ultrasound_flow.py
cp "$here/repair.py" src/train.py
