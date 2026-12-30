#!/bin/bash
set -eu
cd /workspace
here=$(dirname "$(realpath "$0")")
sed -i '/^def register(/,$d' src/utils/ultrasound_flow.py
cat "$here/motion.py" >> src/utils/ultrasound_flow.py
cp "$here/repair.py" src/train.py
