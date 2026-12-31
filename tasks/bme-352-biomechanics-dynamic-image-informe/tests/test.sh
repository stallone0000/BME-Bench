#!/bin/bash
# Hidden verifier entry point (Harbor copies tests/ to /tests after the agent exits).
set -u
mkdir -p /logs/verifier
echo "0.0" > /logs/verifier/reward.txt
G="$(mktemp -d /root/.bmegrade.XXXXXX 2>/dev/null || mktemp -d /tmp/.bmegrade.XXXXXX)"
cleanup() {
  rm -rf "$G" /tmp/bmejob_* 2>/dev/null
}
trap cleanup EXIT
# private copy of the grader; hidden generator files are not readable by the candidate user
cp -r /tests/. "$G"/
chmod -R go-rwx "$G" 2>/dev/null
chmod 700 "$G" /tests 2>/dev/null
# candidate code runs unprivileged (uid 65534) from its own workspace
chown -R 65534:65534 /workspace 2>/dev/null || chmod -R a+rwX /workspace 2>/dev/null
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export BME_WORKSPACE=/workspace BME_LOGDIR=/logs/verifier
cd "$G"
timeout -k 5 585 python3 "$G/grade.py"
rc=$?
if [ ! -s /logs/verifier/results.json ]; then
  echo "{\"counts\": {\"total\": 1, \"pass\": 0, \"fail\": 1}, \"families\": {\"grader\": {\"total\": 1, \"pass_count\": 0, \"fail\": 1}}, \"cases\": [{\"family\": \"grader\", \"name\": \"grader_exit_$rc\", \"passed\": false}]}" > /logs/verifier/results.json
  echo "0.0" > /logs/verifier/reward.txt
fi
cat /logs/verifier/reward.txt
exit 0
