#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONPATH="/workspace:/tests:${PYTHONPATH:-}"

TMP_CLEANUP_DIR="$(mktemp -d /tmp/bme158_verifier_XXXXXX)"
cleanup() {
    rm -rf "${TMP_CLEANUP_DIR}"
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        cat <<'JSON' > /logs/verifier/results.json
{"counts": {"total": 1, "pass": 0, "fail": 1}, "reward": 0.0, "families": {"fatal": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "fatal", "name": "missing_results", "passed": false}]}
JSON
    fi
}
trap cleanup EXIT

export TMPDIR="${TMP_CLEANUP_DIR}"
python3 /tests/verify_all.py
exit 0
