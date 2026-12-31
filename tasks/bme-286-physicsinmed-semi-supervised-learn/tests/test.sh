#!/usr/bin/env bash
set -eu
mkdir -p /logs/verifier
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
echo 0.0 > /logs/verifier/reward.txt
if ! python3 -IB "$(dirname "$0")/verifier_core.py"; then
    echo 0.0 > /logs/verifier/reward.txt
    cat <<'EOF' > /logs/verifier/results.json
{"reward":0.0,"counts":{"total":1,"pass":0,"fail":1},"families":{"crash":{"total":1,"pass":0,"fail":1}},"cases":[{"name":"verifier_crash","family":"crash","passed":false,"detail":"verifier_core.py exited nonzero"}]}
EOF
fi
