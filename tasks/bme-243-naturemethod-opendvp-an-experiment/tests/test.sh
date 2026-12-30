#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

# Restrict /tests to root while grading so unprivileged worker cannot read hidden files
chmod 700 /tests 2>/dev/null || true

cleanup() {
    chmod 755 /tests 2>/dev/null || true
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export TORCH_NUM_THREADS=2

if ! python3 -I -c "import sys; sys.path.insert(0, '/tests'); import grade; raise SystemExit(grade.main())"; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"name":"grader_crash","pass":false,"detail":"verifier crashed"}],"error":"verifier crashed"}\n' > /logs/verifier/results.json
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
fi

if [ ! -f /logs/verifier/reward.txt ]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi
exit 0
