#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 > reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":{"fail":1}},"cases":[{"family":"execution","passed":false}]}' >results.json
tmp=$(mktemp -d)
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT
export TMPDIR="$tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH="" PYTHONDONTWRITEBYTECODE=1
cd /workspace
timeout -k 3 570 python3 -IB /tests/grade.py &
job=$!
while kill -0 "$job" 2>/dev/null; do
    if [ -r /sys/fs/cgroup/memory.stat ]; then
        mem=$(awk '$1=="anon" || $1=="shmem" {s+=$2} END{printf "%.0f",s}' /sys/fs/cgroup/memory.stat)
    else
        mem=$(awk '/^VmRSS:/{s+=$2} END{printf "%.0f",s*1024}' /proc/[0-9]*/status 2>/dev/null || true)
    fi
    if (( mem > 3221225472 )); then
        kill -KILL -- "-$job" || true
        break
    fi
    sleep .2
done
wait "$job" || echo 0.0 >/logs/verifier/reward.txt
exit 0
