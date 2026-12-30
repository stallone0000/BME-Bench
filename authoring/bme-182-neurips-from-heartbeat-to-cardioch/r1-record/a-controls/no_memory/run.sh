#!/bin/bash
set -eu
cd /workspace
bash /solution/solve.sh
# Rigid instead of viscoelastic fixture, with full temporal prediction of u and x.
sed -i "/^    n = len(r)$/i\    a = np.zeros_like(a)" ecg_mesh_model.py
