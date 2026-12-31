#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme_verifier.XXXXXX)"

cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_WORK}"

# Run verifier with clean timeout safety margin inside Harbor's 600s verifier timeout
timeout --signal=TERM --kill-after=15 540 python3 /tests/run_verifier.py
rc=$?

if [[ $rc -eq 124 || $rc -eq 137 ]]; then
    cat > /logs/verifier/results.json <<'EOF'
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"timeout": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "timeout", "name": "verifier_timeout", "passed": false, "detail": "Candidate exceeded 540s verification time limit"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
elif [[ ! -f /logs/verifier/reward.txt || ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"runtime_error": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "runtime_error", "name": "missing_output", "passed": false, "detail": "Verifier exited with code ${rc} without writing outputs"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0
