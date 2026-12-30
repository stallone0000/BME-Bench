#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
temp=$(mktemp -d)
cleanup() { rm -rf "$temp"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
fail() {
    echo 0.0 > reward.txt
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":0},"cases":[{"family":"execution","passed":false,"reason":"%s"}]}\n' "$1" > results.json
}
fail "assessment interrupted"
timeout -k 5 570 python3 -IB /tests/grade.py "$temp" &
guard=$!
peak=0
while kill -0 "$guard" 2>/dev/null; do
    read -r used < /sys/fs/cgroup/memory.current
    if ((used>peak)); then peak=$used; fi
    if ((peak>=3221225472)); then
        kill -TERM "$guard" || true
        wait "$guard" || true
        fail "container memory limit"
        break
    fi
    sleep 0.1
done
wait "$guard" || { if ((peak<3221225472)); then fail "assessment crash or timeout"; fi; }
echo "Observed peak bytes $peak"
exit 0
