#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

TMPDIR_EVAL="$(mktemp -d /tmp/bme235_verify.XXXXXX)"
cleanup() {
  rm -rf "$TMPDIR_EVAL"
}
trap cleanup EXIT

python3 /tests/run_verifier.py "$TMPDIR_EVAL"
rc=$?

if [[ $rc -ne 0 ]] || [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
  cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "verifier_runtime", "name": "orchestrator_crash", "passed": false, "exit_code": $rc}]
}
EOF
  printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
