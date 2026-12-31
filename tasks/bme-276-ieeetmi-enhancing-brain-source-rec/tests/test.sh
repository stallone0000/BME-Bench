#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_GUARD="$(mktemp -d /tmp/bme276_guard_XXXXXX)"
cleanup() {
    rm -rf "$TMP_GUARD"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

timeout 560 python3 /tests/run_verifier.py || true

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<'JSON'
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_timeout_or_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"name": "verifier_timeout_or_crash", "family": "verifier_timeout_or_crash", "passed": false, "detail": {"error": "verifier timed out or exited before writing outputs"}}]
}
JSON
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0
