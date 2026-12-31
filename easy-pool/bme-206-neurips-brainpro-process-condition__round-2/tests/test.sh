#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""

TMPDIR_RUN="$(mktemp -d /tmp/bme206-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_RUN"
}
trap cleanup EXIT

export TMPDIR="$TMPDIR_RUN"

timeout --kill-after=10 580 python3 /tests/verifier.py
rc=$?

if [ "$rc" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    python3 - "$rc" <<'PY'
import json, sys
from pathlib import Path
rc = int(sys.argv[1])
log_dir = Path("/logs/verifier")
log_dir.mkdir(parents=True, exist_ok=True)
if not (log_dir / "results.json").is_file():
    rep = {
        "reward": 0.0,
        "counts": {"total": 1, "pass": 0, "fail": 1},
        "families": {"F0_verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
        "metrics": {},
        "cases": [{"family": "F0_verifier_runtime", "id": "runner_exit", "status": "fail", "detail": f"verifier exited with code {rc}"}],
    }
    (log_dir / "results.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
(log_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
PY
fi

exit 0
