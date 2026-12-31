#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/bme_verifier_XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_WORK}"

if ! python3 /tests/grade.py; then
    if [ ! -f /logs/verifier/results.json ]; then
        cat <<'EOF' > /logs/verifier/results.json
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"grader_entry": {"pass": false}}, "cases": [{"family": "grader_entry", "name": "nonzero_exit", "pass": false, "detail": "grade.py exited nonzero"}]}
EOF
    fi
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf "0.0\n" > /logs/verifier/reward.txt
    fi
fi

if [ ! -f /logs/verifier/reward.txt ]; then
    printf "0.0\n" > /logs/verifier/reward.txt
fi
exit 0
