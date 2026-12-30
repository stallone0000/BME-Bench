#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-245-pnas-stim1-transmembrane-helix-dim"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-245-pnas-stim1-transmembrane-helix-dim"
R1_DIR="${AUTH_DIR}/b-controls/r1"
IMG="bmebench-b-bme-245-pnas-stim1-transmembrane-helix-dim:verify"

# Test 1: Archived r0_winner on probe + 36 scored windows (fast witness proving budget + 3 metric failures)
OUT_R0="${R1_DIR}/out/05_r0_winner"
rm -rf "${OUT_R0}"
mkdir -p "${OUT_R0}/ws"
cp -r "${TASK_DIR}/environment/core" "${OUT_R0}/ws/core"
cp "${TASK_DIR}/environment/driver.py" "${OUT_R0}/ws/driver.py"
python3 - "${TASK_DIR}/environment" "${OUT_R0}/ws" "${AUTH_DIR}/a-controls/r0_winner/rcmodel.py" "${AUTH_DIR}/a-controls/r0_winner/selector.py" <<'PY'
import pathlib, sys
env, ws, rc_ext, sel_ext = map(pathlib.Path, sys.argv[1:5])
marker = "# === EXTENSION ===\n"
for fname, ext in [("rcmodel.py", rc_ext), ("selector.py", sel_ext)]:
    prefix = (env / "core" / fname).read_text().split(marker)[0] + marker
    (ws / "core" / fname).write_text(prefix + ext.read_text())
PY

echo "=== Witness check: 05_r0_winner (36 windows = 6 per regime) ==="
docker run --rm --cpus=2 --network=none \
    -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    -v "${OUT_R0}/ws:/workspace:ro" \
    -v "${TASK_DIR}/tests:/tests:ro" \
    "${IMG}" python3 -c "
import sys, time, numpy as np
sys.path.insert(0, '/workspace'); sys.path.insert(0, '/tests')
import driver, physics_gen, run_verifier
t0 = time.time()
suite = physics_gen.generate_full_suite(seed=2026123047, per_regime=6, N=21, M=20, n_pairs=3200)
inp = suite['inputs']
t1 = time.time()
preds = np.stack([driver.run(inp['cv'][i], inp['exposure'][i], inp['counts'][i], inp['ids'][i], inp['ends'][i]) for i in range(36)])
dt = time.time() - t1
scored = run_verifier.score_predictions(preds, suite['truth'])
print(f'r0_winner 36 wins took {dt:.1f}s (extrapolated 864: {dt*24:.0f}s > 510s limit!)')
print(f'bad_validity={scored[\"bad_validity\"]}, bad_budget={scored[\"bad_budget\"]}/36, max_excess={scored[\"max_budget_excess\"]:.4f}')
for k, arr in scored['sq'].items():
    rms36 = float(np.sqrt(np.mean(arr)))
    lb864 = float(np.sqrt(np.sum(arr) / 864.0))
    print(f'  {k:18s}: rms_36={rms36:.5f} | lower_bound_864={lb864:.5f} | limit={run_verifier.LIMITS_POOLED[k]}')
"

# Test 2: Diagnostic check of Role A's oracle with widened cutoff (6.5, 3.5, ord=12, freq=6) AND proper ridge indices!
OUT_W="${R1_DIR}/out/diag_oracle_wide"
rm -rf "${OUT_W}"
mkdir -p "${OUT_W}/ws" "${OUT_W}/logs"
cp -r "${TASK_DIR}/environment/core" "${OUT_W}/ws/core"
cp "${TASK_DIR}/environment/driver.py" "${OUT_W}/ws/driver.py"
python3 - "${TASK_DIR}/environment" "${OUT_W}/ws" "${TASK_DIR}/solution/rcmodel.py" "${TASK_DIR}/solution/selector.py" <<'PY'
import pathlib, sys
env, ws, rc_ext, sel_ext = map(pathlib.Path, sys.argv[1:5])
marker = "# === EXTENSION ===\n"
prefix_rc = (env / "core" / "rcmodel.py").read_text().split(marker)[0] + marker
body_rc = rc_ext.read_text()
body_rc = body_rc.replace("order+1)[:,None]/4.3", "order+1)[:,None]/6.5")
body_rc = body_rc.replace("freq+1][None,:]/2.25", "freq+1][None,:]/3.5")
body_rc = body_rc.replace("modes(r,phi,8,5)", "modes(r,phi,11,5)")
(ws / "core" / "rcmodel.py").write_text(prefix_rc + body_rc)
prefix_sel = (env / "core" / "selector.py").read_text().split(marker)[0] + marker
(ws / "core" / "selector.py").write_text(prefix_sel + sel_ext.read_text())
PY

echo "=== Diagnostic: oracle with widened cutoff (6.5, 3.5, ord=11, freq=5) on FULL 864-window verifier ==="
docker run --rm --cpus=2 --network=none \
    -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    -v "${OUT_W}/ws:/workspace:ro" \
    -v "${TASK_DIR}/tests:/tests:ro" \
    -v "${OUT_W}/logs:/logs/verifier" \
    "${IMG}" bash /tests/test.sh

echo "Reward(diag_oracle_wide): $(cat "${OUT_W}/logs/reward.txt")"
python3 - "${OUT_W}/logs/results.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("  counts:", d["counts"], "meta:", d.get("meta", {}))
for c in d["cases"]:
    if c["family"] == "pooled_metrics" or not c["passed"]:
        print(f"    {'PASS' if c['passed'] else 'FAIL'} {c['family']} :: {c['name']} -> {c.get('detail','')}")
PY
