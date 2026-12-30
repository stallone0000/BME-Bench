#!/usr/bin/env bash
set -u

export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

TMP_RUN="$(mktemp -d -t sfs_testsh_XXXXXX)"
cleanup() {
    rm -rf "$TMP_RUN"
}
trap cleanup EXIT

timeout 580s python3 -B /tests/verify.py
rc=$?

if [ "$rc" -ne 0 ] || [ ! -s "$LOG_DIR/reward.txt" ] || [ ! -s "$LOG_DIR/results.json" ]; then
    reason="verifier_process_exit_${rc}"
    if [ "$rc" -eq 124 ]; then
        reason="verifier_timeout_580s"
    fi
    cat > "$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "runtime", "name": "verifier_execution", "pass": false, "details": {"reason": "${reason}", "exit_code": ${rc}}}]
}
EOF
    printf "0.0\n" > "$LOG_DIR/reward.txt"
    echo "VERIFIER ABNORMAL EXIT: ${reason}"
fi

exit 0
