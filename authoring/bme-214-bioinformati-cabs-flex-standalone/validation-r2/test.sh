#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

TMP_WORKDIR="$(mktemp -d /tmp/bme214-verify-XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORKDIR"
}
trap cleanup EXIT

python3 /tests/verify.py \
    --workspace /workspace \
    --workdir "$TMP_WORKDIR" \
    --out-json /logs/verifier/results.json \
    --out-reward /logs/verifier/reward.txt
RC=$?

if [ "$RC" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    echo "0.0" > /logs/verifier/reward.txt
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "verifier_crash", "name": "runner_exit", "passed": false, "detail": "verify.py exited with code $RC"}]
}
EOF
fi

exit 0
