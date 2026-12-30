#!/bin/bash
# Hidden verifier entry point. The candidate never runs as root and cannot
# read the grader, its private output directory or the final verdict files.
set -u
mkdir -p /logs/verifier
chown 0:0 /logs/verifier 2>/dev/null || true
chmod 755 /logs/verifier 2>/dev/null || true
fail_json='{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":{"ok":false}},"cases":[{"ok":false,"error":"verifier interrupted"}]}'
printf '0.0\n' >/logs/verifier/reward.txt
printf '%s\n' "$fail_json" >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
chmod 711 "$tmp"
mkdir -m 700 "$tmp/out"
mkdir -m 755 "$tmp/snap"
# Lock the hidden generators away from the unprivileged worker.
chown -R 0:0 /tests 2>/dev/null || true
chmod -R go-rwx /tests 2>/dev/null || true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd /tests
timeout -k 4 575 python3 -IB verify.py "$tmp/snap" "$tmp/out"
status=$?
if [ -s "$tmp/out/results.json" ] && [ -s "$tmp/out/reward.txt" ]; then
  cp "$tmp/out/results.json" /logs/verifier/results.json
  cp "$tmp/out/reward.txt" /logs/verifier/reward.txt
else
  printf '0.0\n' >/logs/verifier/reward.txt
  printf '%s\n' "$fail_json" >/logs/verifier/results.json
fi
echo "verifier exit $status reward $(cat /logs/verifier/reward.txt)"
exit 0
