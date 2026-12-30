#!/usr/bin/env bash
# Runner to evaluate a Role B control variant (blind_ref, nop, bypass, decoupled, strong_seq)
# inside a fresh Docker container against /tests/test.sh.
set -euo pipefail

VARIANT="${1:?usage: run_control.sh <blind_ref|nop|bypass|decoupled|strong_seq>}"
TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-201-iclr-cbramod-a-criss-cross-brain-f"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-201-iclr-cbramod-a-criss-cross-brain-f/b-controls/r1"
OUT_DIR="${CTRL_DIR}/out_${VARIANT}"
WORK_DIR="${CTRL_DIR}/ws_${VARIANT}"

rm -rf "$OUT_DIR" "$WORK_DIR"
mkdir -p "$OUT_DIR" "$WORK_DIR"
cp "$TASK_DIR/environment/"* "$WORK_DIR/"

if [ "$VARIANT" != "nop" ]; then
    cp "$CTRL_DIR/cal_helper.py" "$WORK_DIR/"
    cp "$CTRL_DIR/blind_ref_solver.py" "$WORK_DIR/"
    cp "$CTRL_DIR/wrong_controls.py" "$WORK_DIR/"
fi

python3 - "$VARIANT" "$WORK_DIR" <<'PY'
import pathlib, sys

variant = sys.argv[1]
ws = pathlib.Path(sys.argv[2])

if variant == "nop":
    sys.exit(0)

stripes_path = ws / "stripes.py"
inst_path = ws / "instrument.py"

marker = "    # EXTENSION\n"
s_raw = stripes_path.read_text()
i_raw = inst_path.read_text()
s_pref = s_raw[: s_raw.index(marker) + len(marker)]
i_pref = i_raw[: i_raw.index(marker) + len(marker)]

if variant == "bypass":
    s_ext = """    def pullback(self, embedded, probes):
        return (probes * 0.01).to(torch.float32).contiguous()
"""
    i_ext = """    def transfer(self, pilot, mask, cotangent, basis):
        M = cotangent.shape[0]
        D = basis.shape[0]
        return (cotangent.to(torch.float64).reshape(M, -1) @ basis.to(torch.float64).reshape(D, -1).T) * 0.01

    def recover(self, response, data, sigma, active, faults, groups):
        M, K = data.shape
        H = response.shape[1] - 3 * groups
        return torch.zeros(3 * groups, K, dtype=torch.float64), torch.zeros(H, K, dtype=torch.float64)
"""
else:
    s_ext = """    def pullback(self, embedded, probes):
        from cal_helper import exact_pullback
        return exact_pullback(self, embedded, probes)
"""
    solver_cls = {
        "blind_ref": ("blind_ref_solver", "BlindRefSessionSolver"),
        "decoupled": ("wrong_controls", "DecoupledNaiveSolver"),
        "strong_seq": ("wrong_controls", "StrongSequentialBaselineSolver"),
    }[variant]
    i_ext = f"""    def transfer(self, pilot, mask, cotangent, basis):
        from cal_helper import exact_vgrad
        vgrad32 = exact_vgrad(self.patch_embedding, pilot, mask, cotangent)
        vg64 = vgrad32.to(torch.float64)
        b64 = basis.to(torch.float64)
        self._b_vgrad64 = vg64.detach().cpu().numpy()
        self._b_basis64 = b64.detach().cpu().numpy()
        M = vg64.shape[0]
        D = b64.shape[0]
        return (vg64.reshape(M, -1) @ b64.reshape(D, -1).T).detach()

    def recover(self, response, data, sigma, active, faults, groups):
        from {solver_cls[0]} import {solver_cls[1]}
        if not hasattr(self, "_b_solver") or int(self.frame.index) == 0:
            self._b_solver = {solver_cls[1]}()
        Xhat, Uhat = self._b_solver.step(
            self.frame,
            self._b_vgrad64,
            self._b_basis64,
            response.detach().cpu().numpy(),
            data.detach().cpu().numpy(),
            float(sigma),
            int(active),
            int(faults),
            int(groups),
        )
        return torch.from_numpy(Xhat).to(torch.float64), torch.from_numpy(Uhat).to(torch.float64)
"""

stripes_path.write_text(s_pref + s_ext)
inst_path.write_text(i_pref + i_ext)
PY

docker run --rm --cpus=2 \
  -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  -v "$WORK_DIR:/workspace" \
  -v "$TASK_DIR/tests:/tests:ro" \
  -v "$OUT_DIR:/logs/verifier" \
  bmebench-b-bme-201-iclr-cbramod-a-criss-cross-brain-f:verify \
  bash /tests/test.sh

echo "=== VARIANT: $VARIANT | REWARD: $(cat "$OUT_DIR/reward.txt") ==="
python3 - "$OUT_DIR/results.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("counts:", d["counts"])
for f, v in d["families"].items():
    print(f"  {f:40s} pass={v['pass']}/{v['total']} passed={v['passed']}")
m = d.get("metrics", {})
if "global_means" in m:
    print("global_means:", m["global_means"])
if "regime_maxes" in m:
    for reg, vals in m["regime_maxes"].items():
        print(f"  max[{reg:30s}]: {vals}")
print("elapsed:", m.get("elapsed_sec"), "rss:", m.get("peak_rss_mib"))
PY
