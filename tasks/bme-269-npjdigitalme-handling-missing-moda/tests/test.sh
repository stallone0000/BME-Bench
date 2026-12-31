#!/bin/bash
# Role B hidden verifier entry point (Harbor main container).
mkdir -p /logs/verifier
cleanup() {
  pkill -u 65534 -f "/run/worker.py" >/dev/null 2>&1 || true
  rm -rf /tmp/bmeg_* 2>/dev/null || true
}
trap cleanup EXIT
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
rm -f /logs/verifier/reward.txt /logs/verifier/results.json
cd /tests || exit 0
timeout -k 5 585 python3 -I /tests/grade.py > /logs/verifier/grader.log 2>&1
rc=$?
if [ ! -s /logs/verifier/reward.txt ]; then
  echo "0.0" > /logs/verifier/reward.txt
  printf '{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"execution": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "execution", "name": "grader_completed", "passed": false, "rc": %d}]}\n' "$rc" > /logs/verifier/results.json
fi
tail -n 12 /logs/verifier/grader.log
cat /logs/verifier/reward.txt
exit 0
