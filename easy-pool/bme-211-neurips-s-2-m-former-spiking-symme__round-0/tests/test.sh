#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMPDIR_WORK="$(mktemp -d /tmp/bme211_verify.XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/verify.py --tmpdir "$TMPDIR_WORK" --out-dir /logs/verifier
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    echo "0.0" > /logs/verifier/reward.txt
    cat > /logs/verifier/results.json <<EOF
{"counts": {"total": 1, "pass": 0, "fail": 1}, "reward": 0.0, "families": {"grader_internal": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "grader_internal", "name": "verifier_crash_fallback", "passed": false, "detail": "verify.py exited with rc=$rc without outputs"}]}
EOF
fi

exit 0
