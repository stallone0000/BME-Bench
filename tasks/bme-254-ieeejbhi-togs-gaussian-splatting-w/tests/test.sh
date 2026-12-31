#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

OUT_DIR="/logs/verifier"
mkdir -p "$OUT_DIR"

TMP_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

fail_fallback() {
    local msg="$1"
    python3 - "$OUT_DIR" "$msg" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
msg = sys.argv[2]
payload = {
    "counts": {"total": 1, "pass": 0, "fail": 1},
    "all_passed": False,
    "families": {"verifier_bootstrap": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
    "cases": [{"family": "verifier_bootstrap", "name": "bootstrap", "passed": False, "detail": msg}],
}
(out / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
(out / "reward.txt").write_text("0.0\n")
PY
    exit 0
}

g++ -O3 -std=c++17 -shared -fPIC /tests/render_engine.cpp -o "$TMP_DIR/librender_engine.so" 2>"$TMP_DIR/compile.err"
if [ $? -ne 0 ]; then
    fail_fallback "Failed to compile render_engine.cpp: $(cat "$TMP_DIR/compile.err")"
fi

python3 /tests/run_verifier.py --lib "$TMP_DIR/librender_engine.so" --out-dir "$OUT_DIR"
rc=$?

if [ ! -f "$OUT_DIR/reward.txt" ] || [ ! -f "$OUT_DIR/results.json" ]; then
    fail_fallback "Verifier exited with status $rc without writing reward/results"
fi

exit 0
