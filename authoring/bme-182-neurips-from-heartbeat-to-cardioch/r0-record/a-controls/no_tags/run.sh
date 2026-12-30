#!/bin/bash
set -eu
bash /solution/solve.sh
sed -i '/^        if it >= 2:/,/^            rhs += vec/d' /workspace/ecg_mesh_model.py
