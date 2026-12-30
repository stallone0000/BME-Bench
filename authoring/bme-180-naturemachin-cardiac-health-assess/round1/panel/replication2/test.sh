#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
rm -f /logs/verifier/results.json
TMPDIR_WORK="$(mktemp -d /tmp/bme180-verify-XXXXXX)"

cleanup() {
    rm -rf "$TMPDIR_WORK"
}
trap cleanup EXIT

# Default safe failure state if verifier crashes or times out
printf '0.0\n' > /logs/verifier/reward.txt

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

timeout -k 10 1170 python3 -IBu /tests/verify.py
rc=$?

if [[ $rc -ne 0 ]] || [[ ! -s /logs/verifier/results.json ]]; then
    reason="verifier exited with code ${rc}"
    if [[ $rc -eq 124 ]]; then
        reason="verifier timed out after 1170s"
    fi
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "verifier_runtime", "name": "execution", "pass": false, "detail": "${reason}"}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
