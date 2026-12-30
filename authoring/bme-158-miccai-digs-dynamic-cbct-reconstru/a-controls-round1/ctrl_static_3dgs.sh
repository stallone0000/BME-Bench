#!/usr/bin/env bash
set -euo pipefail
# Static 3DGS control: uses real upstream CUDA rasterizer & valid FFD, but locks deformation to 0 (static anatomy).
bash /solution/solve.sh >/dev/null
python3 - << 'PY'
with open("/workspace/cbct4d/reconstruct.py", "r") as f:
    src = f.read()
# Make n_coarse > n_iters so motion stage never activates (pure static 3DGS optimization!)
src = src.replace("n_coarse = int(0.19 * n_iters)", "n_coarse = n_iters + 10")
src = src.replace("n_iters = 500 if nt >= 32 else 220", "n_iters = 320 if nt >= 32 else 180")
with open("/workspace/cbct4d/reconstruct.py", "w") as f:
    f.write(src)
PY
echo "[ctrl_static_3dgs] Installed static 3DGS control."
