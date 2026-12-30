#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
TMPDIR="$(mktemp -d /tmp/bme140-verify.XXXXXX)"

cleanup() {
    chmod -R u+w "$TMPDIR" 2>/dev/null || true
    rm -rf "$TMPDIR" 2>/dev/null || true
}
trap cleanup EXIT

OPENBLAS_NUM_THREADS=1 \
OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 \
PYTHONDONTWRITEBYTECODE=1 \
python3 -I /tests/grade.py "$TMPDIR"
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    echo "0.0" > /logs/verifier/reward.txt
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 19, "pass": 0, "fail": 19},
  "families": {},
  "worker": {"returncode": $rc, "grader_crash": true},
  "cases": []
}
EOF
fi
exit 0
