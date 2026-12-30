#!/bin/bash
set -eu
d=$(dirname "$(realpath "$0")")
cd /workspace
cp "$d/frontend.py" acquisition.py
sed -i '/^    def recover(/,$d' ecg_mesh_model.py
cat "$d/inverse.py" >> ecg_mesh_model.py
