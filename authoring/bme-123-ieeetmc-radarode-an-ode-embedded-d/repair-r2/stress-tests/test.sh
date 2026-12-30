#!/usr/bin/env bash
set -uo pipefail
out=/logs/verifier
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$(mktemp -d /tmp/stream-test.XXXXXXXX)"
trap 'rm -rf -- "$TMPDIR"' EXIT
cd /tests
timeout -k 10 980 python3 -IB -c 'import sys; sys.path.insert(0, "/tests"); import verify_blind; verify_blind.main()'
rc=$?
if [[ $rc != 0 || ! -s $out/reward.txt || ! -s $out/results.json ]]; then
    echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"verifier_runtime":{"pass":0,"fail":1,"passed":false}},"cases":[{"family":"verifier_runtime","name":"verifier_exit","passed":false,"detail":"Verifier failed or timed out"}]}' > "$out/results.json"
    printf '0.0\n' > "$out/reward.txt"
fi
