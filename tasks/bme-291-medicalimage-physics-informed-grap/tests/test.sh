#!/usr/bin/env bash
set -uo pipefail

OUT_DIR="/logs/verifier"
mkdir -p "$OUT_DIR"

cleanup() {
    chmod 0755 /tests 2>/dev/null || true
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1

timeout --kill-after=5 590 python3 -B /tests/verifier.py --out "$OUT_DIR"
RC=$?

if [[ ! -s "$OUT_DIR/results.json" || ! -s "$OUT_DIR/reward.txt" ]]; then
    if [[ $RC -eq 124 || $RC -eq 137 ]]; then
        REASON="verifier_timeout_590s"
    else
        REASON="verifier_nonzero_exit_${RC}"
    fi
    python3 -B - "$OUT_DIR" "$REASON" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
reason = sys.argv[2]
report = {
    "counts": {"total": 1, "pass": 0, "fail": 1},
    "reward": 0.0,
    "families": {"verifier_guard": {"pass": 0, "total": 1, "passed": False}},
    "cases": [{"family": "verifier_guard", "name": "outer_guard", "passed": False, "detail": reason}],
}
(out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
(out / "reward.txt").write_text("0.0\n", encoding="utf-8")
PY
fi

exit 0
