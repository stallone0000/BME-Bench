#!/bin/bash
set -eu
cd /workspace
d=$(dirname "$(realpath "$0")")
cp /work/a-controls/strong_competent_baseline/frontend.py acquisition.py
sed -i '/^    def recover(/,$d' ecg_mesh_model.py
cat "$d/inverse.py" >> ecg_mesh_model.py
