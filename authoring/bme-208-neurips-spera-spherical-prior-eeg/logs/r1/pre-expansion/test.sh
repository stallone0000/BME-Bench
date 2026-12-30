#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
rm -f /logs/verifier/results.json /logs/verifier/reward.txt

TMP_WORK="$(mktemp -d /tmp/verify_work_XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 -u /tests/verify.py
rc=$?

if [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runner":{"passed":false,"pass":0,"total":1}},"cases":[{"name":"runner.exit","passed":false,"detail":"verify.py exited %d without writing outputs"}]}\n' "$rc" > /logs/verifier/results.json
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
