#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

TMP_WORK=""
cleanup() {
    if [ -n "$TMP_WORK" ] && [ -d "$TMP_WORK" ]; then
        rm -rf "$TMP_WORK"
    fi
}
trap cleanup EXIT

rm -f "$LOG_DIR/results.json" "$LOG_DIR/reward.txt"

timeout 560 python3 /tests/verifier_main.py
STATUS=$?

if [ ! -f "$LOG_DIR/reward.txt" ] || [ ! -f "$LOG_DIR/results.json" ]; then
    cat > "$LOG_DIR/results.json" <<EOF
{
  "reward": 0.0,
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"F0_contract_prefix_and_import": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "F0_contract_prefix_and_import", "name": "verifier_subprocess", "passed": false, "detail": "Verifier subprocess terminated abnormally with exit code ${STATUS}"}]
}
EOF
    printf "0.0\n" > "$LOG_DIR/reward.txt"
fi

exit 0
