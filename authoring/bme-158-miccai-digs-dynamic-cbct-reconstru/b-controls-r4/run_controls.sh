#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-158-miccai-digs-dynamic-cbct-reconstru"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-158-miccai-digs-dynamic-cbct-reconstru"
CTRL_ROOT="${AUTH_DIR}/b-controls-r4"
IMAGE="bmebench-b-bme-158-miccai-digs-dynamic-cbct-reconstru:verify"

mkdir -p "${CTRL_ROOT}/logs"

# Extract oracle's valid modules into a staging area so controls can cleanly test specific ablations
ORACLE_STAGE="${CTRL_ROOT}/oracle_stage"
rm -rf "${ORACLE_STAGE}"
mkdir -p "${ORACLE_STAGE}"
cp -a "${TASK_DIR}/environment/cbct4d" "${ORACLE_STAGE}/cbct4d"
docker run --rm --cpus=2 \
  -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  -v "${TASK_DIR}/solution:/sol:ro" \
  -v "${ORACLE_STAGE}/cbct4d:/workspace/cbct4d" \
  "${IMAGE}" bash /sol/solve.sh

# ------------------------------------------------------------------
# Control 2: standalone-bypass (valid FFD/render_query/panel, but
# bypasses GaussianRasterizer dynamic grad AND FFD.forward in hook)
# ------------------------------------------------------------------
rm -rf "${CTRL_ROOT}/ctrl2_bypass"
cp -a "${ORACLE_STAGE}/cbct4d" "${CTRL_ROOT}/ctrl2_bypass"
cat <<'PY' > "${CTRL_ROOT}/ctrl2_bypass/reconstruct.py"
import argparse, os
import numpy as np
from cbct4d.panel import calibrated_scene

def reconstruct_scan(input_npz: str, output_dir: str, seed: int = 0) -> None:
    os.makedirs(output_dir, exist_ok=True)
    calibrated_scene(input_npz, output_dir)
    rng = np.random.RandomState(seed)
    n_g = 256
    xyz = rng.uniform(-0.5, 0.5, size=(n_g, 3)).astype(np.float32)
    density = np.full((n_g, 1), 0.01, dtype=np.float32)
    scaling = np.full((n_g, 3), 0.05, dtype=np.float32)
    rotation = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n_g, 1))
    np.savez(os.path.join(output_dir, "model.npz"), xyz=xyz, density=density, scaling=scaling, rotation=rotation)

def evaluate_deformation(model_dir: str, points_world: np.ndarray, timestamps: np.ndarray):
    pts = np.asarray(points_world, dtype=np.float32)
    ts = np.asarray(timestamps, dtype=np.float32).reshape(-1)
    T, P = len(ts), len(pts)
    # Disconnected analytical lookup bypassing cbct4d.ffd.FFD!
    disp = np.zeros((T, P, 3), dtype=np.float32)
    disp[:, :, 2] = 0.02 * np.sin(2 * np.pi * ts)[:, None]
    jac = np.broadcast_to(np.eye(3, dtype=np.float32), (T, P, 3, 3)).copy()
    return disp, jac

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    reconstruct_scan(a.input, a.output, seed=a.seed)

if __name__ == "__main__":
    main()
PY

# ------------------------------------------------------------------
# Control 3: decoupled-static-naive (naive PanelStream ignoring lag,
# charge sharing, dose loss, gauge outliers + static reconstruction)
# ------------------------------------------------------------------
rm -rf "${CTRL_ROOT}/ctrl3_naive"
cp -a "${ORACLE_STAGE}/cbct4d" "${CTRL_ROOT}/ctrl3_naive"
cat <<'PY' > "${CTRL_ROOT}/ctrl3_naive/panel.py"
import os, tempfile
import numpy as np

class PanelStream:
    def __init__(self, mix):
        self.mix = np.asarray(mix, dtype=np.float32)
        phi = np.arange(8) * np.pi / 8
        self.axes = np.stack((np.cos(phi), np.sin(phi)), axis=1)

    def step(self, projections, invalid, gauge, monitor, soft, scatter, retain):
        # Naive least squares (no outlier rejection), naive mean monitor, no lag/dose/sharing/scatter!
        shift = (self.axes.T @ np.asarray(gauge, dtype=np.float64) / 4.0).clip(-16.0, 16.0).astype(np.float32)
        g = max(float(np.mean(monitor)), 0.1)
        read = np.exp(-np.asarray(projections, dtype=np.float64)) / g
        mono = np.maximum(-np.log(np.clip(read, 1e-4, 1.0)), 0.0)
        mono[np.asarray(invalid, dtype=bool)] = 0.0
        return mono.astype(np.float32), shift

def calibrated_scene(input_npz, output_dir):
    from cbct4d.dataset import Scene
    with np.load(input_npz, allow_pickle=False) as f:
        scan = dict(f)
    st = PanelStream(scan["mix"])
    out = [st.step(*args) for args in zip(*(scan[k] for k in ("projections","invalid","gauge","monitor","soft","scatter","retain")))]
    lines, offs = np.stack([x[0] for x in out]), np.stack([x[1] for x in out])
    np.savez(os.path.join(output_dir, "panel.npz"), mono=lines, shift=offs)
    scan["offDetector"] = scan["offDetector"] + offs.T
    scan["projections"] = lines
    with tempfile.NamedTemporaryFile(suffix=".npz") as tmp:
        np.savez(tmp, **scan); tmp.flush()
        return Scene(tmp.name, data_device="cuda", shuffle=False)
PY

# ------------------------------------------------------------------
# Control 4: archived Round 1 winning strategy (gpt-6.2-sol medium)
# ------------------------------------------------------------------
rm -rf "${CTRL_ROOT}/ctrl4_r1_winner"
cp -a "${AUTH_DIR}/b-controls/r1-winner/cbct4d" "${CTRL_ROOT}/ctrl4_r1_winner"

# ------------------------------------------------------------------
# Control 5: Strong Competent Baseline A (full FFD + mass-conserving
# render_query + DCT-denoised PanelStream + full alternating-arm tag
# bundle adjustment + CUDA-graphed joint 4D Gaussian fit, restricted
# to classical single-mode Rank-1 respiratory model!)
# ------------------------------------------------------------------
rm -rf "${CTRL_ROOT}/ctrl5_strong_rank1"
cp -a "${ORACLE_STAGE}/cbct4d" "${CTRL_ROOT}/ctrl5_strong_rank1"
python3 - <<PY
from pathlib import Path
p = Path("${CTRL_ROOT}/ctrl5_strong_rank1/reconstruct.py")
s = p.read_text()
assert "if i == 42:\n            active.fill_(1.0)" in s
# Keep only mode 0 active during tag fit and zero out ranks 1,2 before joint fit
s = s.replace("if i == 42:\n            active.fill_(1.0)", "if i == 42:\n            pass  # classical rank-1 single-mode baseline")
s = s.replace("return field.detach(), clock.detach()", "f = field.detach().clone(); c = clock.detach().clone(); f[..., 1:] = 0.0; c[:, 1:] = 0.0; return f, c")
s = s.replace("v_grid = torch.nn.Parameter(field.clone())", "v_grid = torch.nn.Parameter(field[..., :1].clone())")
s = s.replace("t_grid = torch.nn.Parameter(clock.clone())", "t_grid = torch.nn.Parameter(clock[:, :1].clone())")
s = s.replace("1.2 * (v_grid - field).square().mean()", "1.2 * (v_grid - field[..., :1]).square().mean()")
s = s.replace("0.001 * (time - basis @ clock).square().mean()", "0.001 * (time - basis @ clock[:, :1]).square().mean()")
p.write_text(s)
PY

# ------------------------------------------------------------------
# Control 6: Strong Competent Baseline B (full FFD + mass-conserving
# render_query + DCT-denoised PanelStream + full Rank-3 CUDA-graphed
# 4D Gaussian reconstruction from projections only, ignoring tags —
# i.e. upgraded Round 1 winning strategy with full Round 4 physics!)
# ------------------------------------------------------------------
rm -rf "${CTRL_ROOT}/ctrl6_strong_upgraded_r1"
cp -a "${AUTH_DIR}/b-controls/r1-winner/cbct4d" "${CTRL_ROOT}/ctrl6_strong_upgraded_r1"
cp -a "${ORACLE_STAGE}/cbct4d/panel.py" "${CTRL_ROOT}/ctrl6_strong_upgraded_r1/panel.py"
cp -a "${ORACLE_STAGE}/cbct4d/gaussian/render_query.py" "${CTRL_ROOT}/ctrl6_strong_upgraded_r1/gaussian/render_query.py"
cp -a "${ORACLE_STAGE}/cbct4d/ffd.py" "${CTRL_ROOT}/ctrl6_strong_upgraded_r1/ffd.py"

run_ctrl() {
    local name="$1"
    local cbct_dir="$2"
    local log_dir="${CTRL_ROOT}/logs/${name}"
    rm -rf "${log_dir}"
    mkdir -p "${log_dir}"
    echo ">>> Running control: ${name}"
    docker run --rm --gpus all --cpus=2 \
      -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
      -v "${TASK_DIR}/tests:/tests:ro" \
      -v "${cbct_dir}:/workspace/cbct4d:ro" \
      -v "${log_dir}:/logs/verifier" \
      "${IMAGE}" /tests/test.sh
    echo ">>> ${name} reward: $(cat "${log_dir}/reward.txt")"
}

run_ctrl "ctrl2_bypass" "${CTRL_ROOT}/ctrl2_bypass"
run_ctrl "ctrl3_naive" "${CTRL_ROOT}/ctrl3_naive"
run_ctrl "ctrl4_r1_winner" "${CTRL_ROOT}/ctrl4_r1_winner"
run_ctrl "ctrl5_strong_rank1" "${CTRL_ROOT}/ctrl5_strong_rank1"
run_ctrl "ctrl6_strong_upgraded_r1" "${CTRL_ROOT}/ctrl6_strong_upgraded_r1"
