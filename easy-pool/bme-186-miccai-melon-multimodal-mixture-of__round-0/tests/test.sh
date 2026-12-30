#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/verifier_work.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OMP_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export TMPDIR="${TMP_DIR}"

timeout -k 10 540 python3 /tests/verify_monitor.py > "${TMP_DIR}/stdout.log" 2> "${TMP_DIR}/stderr.log"
RC=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    ERR_TAIL="$(tail -n 30 "${TMP_DIR}/stderr.log" 2>/dev/null | tr '\n' ' ' | sed 's/"/\\"/g')"
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runner": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"name": "verifier_execution", "family": "runner", "pass": false, "details": {"exit_code": ${RC}, "stderr_tail": "${ERR_TAIL}"}}]
}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

cat "${TMP_DIR}/stdout.log" || true
cat "${TMP_DIR}/stderr.log" >&2 || true
exit 0
