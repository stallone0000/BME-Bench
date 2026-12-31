#!/bin/bash
# Hidden verifier entry point (runs in the main container after the agent exits).
mkdir -p /logs/verifier
echo "0.0" > /logs/verifier/reward.txt
WORK="$(mktemp -d /tmp/bmeverify.XXXXXX)"
cleanup() { rm -rf "$WORK"; find /workspace -maxdepth 2 -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" BME_TMP="$WORK"
cd /tests || exit 0
if ! timeout 2300 python3 /tests/grade.py "$WORK" 2>&1 | tee /logs/verifier/grader.log; then
  echo "grader error" >> /logs/verifier/grader.log
fi
if [ ! -s /logs/verifier/results.json ]; then
  echo '{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {}, "cases": [{"name": "grader_completed", "passed": false}]}' > /logs/verifier/results.json
  echo "0.0" > /logs/verifier/reward.txt
fi
cat /logs/verifier/reward.txt
exit 0
