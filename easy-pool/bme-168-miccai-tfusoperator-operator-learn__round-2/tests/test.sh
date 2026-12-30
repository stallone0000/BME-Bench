#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_DIR=""
cleanup() {
    if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
        rm -rf "${TMP_DIR}"
    fi
}
trap cleanup EXIT

# Isolate /tests from the unprivileged uid/gid 65534 worker process
chmod 700 /tests 2>/dev/null || true

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

if ! python3 /tests/verify.py; then
    if [[ ! -f /logs/verifier/reward.txt ]]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
    if [[ ! -f /logs/verifier/results.json ]]; then
        cat <<'EOF' > /logs/verifier/results.json
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_crash": {"pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "verifier_crash", "name": "verify_py_nonzero", "passed": false, "detail": "verify.py exited non-zero"}]
}
EOF
    fi
fi

exit 0
