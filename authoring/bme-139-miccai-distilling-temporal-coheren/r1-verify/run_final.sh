#!/bin/bash
set -eu
ROOT=/data/shared/benchmarks/bme-bench
TASK=$ROOT/tasks/bme-139-miccai-distilling-temporal-coheren
CTRL=$ROOT/authoring/bme-139-miccai-distilling-temporal-coheren/a-controls
OUT=$ROOT/authoring/bme-139-miccai-distilling-temporal-coheren/r1-verify/final
IMG=bmebench-a-bme-139-miccai-distilling-temporal-coheren:r1

docker build -q -t "$IMG" "$TASK/environment/"
mkdir -p "$OUT"/{oracle,strong,r0,r0_nocond,nop}

t0=$(date +%s.%N)
docker run --rm --network none --cpus 2 --memory 4g \
  -v "$TASK/solution:/solution:ro" \
  -v "$TASK/tests:/tests_src:ro" \
  -v "$OUT/oracle:/logs/verifier" \
  "$IMG" bash -c 'cp -r /tests_src /tests && python3 /workspace/smoke.py && bash /solution/solve.sh && python3 /workspace/smoke.py && bash /tests/test.sh && chmod 666 /logs/verifier/*' >"$OUT/oracle.log" 2>&1
t1=$(date +%s.%N)
wall=$(python3 -c "print(f'{float($t1)-float($t0):.2f}')")
echo "FINAL oracle wall=${wall}s reward=$(cat "$OUT/oracle/reward.txt")"

run_c() {
  local tag=$1 cname=$2
  docker run --rm --network none --cpus 2 --memory 4g \
    -v "$CTRL:/controls:ro" \
    -v "$TASK/tests:/tests_src:ro" \
    -v "$OUT/$tag:/logs/verifier" \
    "$IMG" bash -c "cp -r /tests_src /tests && bash /controls/$cname/apply.sh && bash /tests/test.sh && chmod 666 /logs/verifier/*" >"$OUT/$tag.log" 2>&1
  echo "FINAL $tag reward=$(cat "$OUT/$tag/reward.txt")"
}

run_c strong strong_competent_baseline &
run_c r0 r0_winner &
run_c r0_nocond r0_winner_nocond &
run_c nop nop &
wait
echo "FINAL VERIFICATION COMPLETE"
