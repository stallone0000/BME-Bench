#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR=""
cleanup() {
    if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
        rm -rf "${TMP_DIR}"
    fi
}
trap cleanup EXIT

TMP_DIR="$(mktemp -d -t bme168_test_XXXXXX)"
chmod 700 "${TMP_DIR}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

if ! python3 /tests/verify.py; then
    if [[ ! -f /logs/verifier/results.json ]]; then
        cat <<'JSON' > /logs/verifier/results.json
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"grader_error": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "grader.crash", "family": "grader_error", "passed": false, "detail": "verify.py exited non-zero"}]
}
JSON
    fi
    echo "0.0" > /logs/verifier/reward.txt
fi

if [[ ! -f /logs/verifier/reward.txt ]]; then
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
