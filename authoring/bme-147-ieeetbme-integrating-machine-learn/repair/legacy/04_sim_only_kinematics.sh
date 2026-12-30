#!/usr/bin/env bash
set -euo pipefail
# Control 4: Simulation-Only Direct Collocation (Paper's Simulation baseline: kinematics + contact physics, NO ML GRF/COP!)
WS="${WORKSPACE_DIR:-/workspace}"
SOL_DIR="${SOL_DIR:-/sol_ro}"

WORKSPACE_DIR="${WS}" bash "${SOL_DIR}/solve.sh" >/dev/null

python3 - "${WS}/gait_dynamics/direct_collocation/hybrid_tracker.py" <<'PY'
import sys
p = sys.argv[1]
txt = open(p).read()
# Zero out ML GRF and ML COP tracking weights cleanly (pure kinematic-tracking simulation!)
txt = txt.replace("+ (340.0 * grf_boost) * J_grf", "+ 0.0 * J_grf")
txt = txt.replace("+ (60.0 * grf_boost) * J_cop", "+ 0.0 * J_cop")
open(p, "w").write(txt)
PY
echo "Control 04 (sim_only_kinematics) installed."
