#!/bin/bash
# Hidden verifier entry point: fresh evaluation of the submitted wbc sources.
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"integration":false},"cases":[{"name":"verification incomplete","family":"integration","pass":false}]}' > /logs/verifier/results.json
work=$(mktemp -d /tmp/bmeverify.XXXXXX)
cleanup() {
  pkill -9 -u 65534 >/dev/null 2>&1 || true
  rm -rf "$work"
}
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd /tests || exit 0
timeout -k 5 590 python3 -I -B /tests/grade.py "$work" 2> /logs/verifier/grader.log || echo "grader exit $?" >> /logs/verifier/grader.log
cat /logs/verifier/reward.txt
exit 0
