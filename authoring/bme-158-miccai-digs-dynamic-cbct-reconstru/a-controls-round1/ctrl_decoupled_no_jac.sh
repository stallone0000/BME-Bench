#!/usr/bin/env bash
set -euo pipefail
# Paper Ablation 1 (Decoupled / No Deformation-Informed Covariance Warping):
# Same multi-stage FFD optimization as oracle, but omits deformJacobians (K=None) during rasterizer training!
bash /solution/solve.sh >/dev/null
python3 - << 'PY'
with open("/workspace/cbct4d/reconstruct.py", "r") as f:
    src = f.read()
src = src.replace("deformJacobians=K.contiguous() if K is not None else None,", "deformJacobians=None,")
with open("/workspace/cbct4d/reconstruct.py", "w") as f:
    f.write(src)
PY
echo "[ctrl_decoupled_no_jac] Installed decoupled no-Jacobian control."
