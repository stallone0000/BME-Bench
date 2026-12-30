#!/usr/bin/env bash
set -euo pipefail

TASK=/data/shared/benchmarks/bme-bench/tasks/bme-140-iros-cr-solver-gpu-accelerated-kin
BASE=/data/shared/benchmarks/bme-bench/authoring/bme-140-iros-cr-solver-gpu-accelerated-kin/b-controls
CTRL=$BASE/r1-controls
IMG=bmebench-b-bme-140-iros-cr-solver-gpu-accelerated-kin:verify

rm -rf "$CTRL"
mkdir -p "$CTRL"

add_respond() {
    local dst="$1/arm/tdcr_robot.py"
    sed -i '/# TODO implement the calibrated/,$d' "$dst"
    cat >>"$dst" <<'PY'
        command = np.asarray(command, dtype=np.float64)
        w = case['lag'][..., None]
        prev = np.concatenate([command[:1], command[:-1]])
        mix = (1.0 - w) * command + w * prev
        return np.einsum('...ab,...b->...a', case['gain'], mix) + case['bias']
PY
}

# 1. nop (untouched starter workspace)
mkdir -p "$CTRL/nop/ws" "$CTRL/nop/logs"
cp -r "$TASK/environment/arm" "$CTRL/nop/ws/"

# 2. standalone-bypass (writes standalone script & precomputed file outside arm, leaves starter arm)
mkdir -p "$CTRL/standalone-bypass/ws" "$CTRL/standalone-bypass/logs"
cp -r "$TASK/environment/arm" "$CTRL/standalone-bypass/ws/"
cat >"$CTRL/standalone-bypass/ws/bypass_solver.py" <<'PY'
import numpy as np
np.save('/workspace/precomputed_plan.npy', np.zeros((33, 4, 2)))
print('bypass built')
PY

# 3a. decoupled-static (correct respond, linear endpoint ramp)
mkdir -p "$CTRL/decoupled-static/ws" "$CTRL/decoupled-static/logs"
cp -r "$TASK/environment/arm" "$CTRL/decoupled-static/ws/"
add_respond "$CTRL/decoupled-static/ws"

# 3b. decoupled-knotonly (correct respond, continuation + full-horizon LM, but knot-only clearance)
mkdir -p "$CTRL/decoupled-knotonly/ws" "$CTRL/decoupled-knotonly/logs"
cp -r "$TASK/environment/arm" "$CTRL/decoupled-knotonly/ws/"
add_respond "$CTRL/decoupled-knotonly/ws"
cp "$BASE/solvers/lmcore.py" "$CTRL/decoupled-knotonly/ws/arm/lmcore.py"
cat >"$CTRL/decoupled-knotonly/ws/arm/traj_optimizer.py" <<'PY'
import numpy as np
from .lmcore import TrajOptimizer as _T
class TrajOptimizer(_T):
    MODE = 'ramp'
    KW = dict(swept=False, obs_margin=0.25)
PY

# 4a. round0-winner (archived Round 0 winning strong Gauss-Newton baseline)
mkdir -p "$CTRL/round0-winner/ws" "$CTRL/round0-winner/logs"
cp -r "$TASK/environment/arm" "$CTRL/round0-winner/ws/"
add_respond "$CTRL/round0-winner/ws"
cp "$BASE/round0/strong.py" "$CTRL/round0-winner/ws/arm/traj_optimizer.py"

# 4b. strong-competent-baseline (Round 1 full-batch LM from ramp with all R1 bounds + swept obs + selfgap)
mkdir -p "$CTRL/strong-competent-baseline/ws" "$CTRL/strong-competent-baseline/logs"
cp -r "$TASK/environment/arm" "$CTRL/strong-competent-baseline/ws/"
add_respond "$CTRL/strong-competent-baseline/ws"
cp "$BASE/solvers/lmcore.py" "$CTRL/strong-competent-baseline/ws/arm/lmcore.py"
cp "$BASE/solvers/opt_ramp.py" "$CTRL/strong-competent-baseline/ws/arm/traj_optimizer.py"

# 5. tamper-probe (edits fixed arm/cc_robot.py to verify hash gate fails closed)
mkdir -p "$CTRL/tamper-probe/ws" "$CTRL/tamper-probe/logs"
cp -r "$TASK/environment/arm" "$CTRL/tamper-probe/ws/"
add_respond "$CTRL/tamper-probe/ws"
echo "# tampered" >> "$CTRL/tamper-probe/ws/arm/cc_robot.py"

for name in nop standalone-bypass decoupled-static decoupled-knotonly round0-winner strong-competent-baseline tamper-probe; do
    echo "=== Control: $name ==="
    docker run --rm --network=none --memory=3g --cpus=2 \
        -v "$TASK/tests:/tests:ro" \
        -v "$CTRL/$name/ws/arm:/workspace/arm:ro" \
        -v "$CTRL/$name/logs:/logs/verifier" \
        "$IMG" bash /tests/test.sh
    reward=$(cat "$CTRL/$name/logs/reward.txt")
    echo "  reward=$reward"
done
