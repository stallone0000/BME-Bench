#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
cd /workspace
sed -i '/^def register(/,$d' src/utils/ultrasound_flow.py
cat "$here/registration.py" >> src/utils/ultrasound_flow.py
cp "$here/repair.py" src/train.py
