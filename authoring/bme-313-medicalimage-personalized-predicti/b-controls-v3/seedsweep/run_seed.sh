#!/usr/bin/env bash
# run_seed.sh <master_seed> <shuffle_seed> : oracle on alternate hidden cohort (private robustness check)
set -euo pipefail
TASK=/data/shared/benchmarks/bme-bench/tasks/bme-313-medicalimage-personalized-predicti
H="$(cd "$(dirname "$0")" && pwd)"
S=$1; SH=$2
T=$(mktemp -d /tmp/b313seed.XXXX); WS=$(mktemp -d /tmp/b313ws.XXXX); LOG=$H/oracle_$S; rm -rf $LOG; mkdir -p $LOG
cp -a $TASK/tests/. $T/; cp -a $TASK/environment/*.py $WS/
sed -i "s/master_seed: int = 2027010917/master_seed: int = $S/" $T/hidden_gen.py
sed -i "s/default_rng(8830211)/default_rng($SH)/" $T/grade.py
chmod -R a+rwX $T $WS $LOG
CN=b313-seed-$S
trap 'docker rm -f $CN >/dev/null 2>&1 || true; rm -rf $T $WS' EXIT
timeout 700 docker run --rm --name $CN --cpus=2 --memory=4g -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none \
  -v $WS:/workspace -v $TASK/solution:/solution:ro -v $T:/tests:ro -v $LOG:/logs/verifier \
  bmebench-b-bme-313-medicalimage-personalized-predicti:verify bash -c "bash /solution/solve.sh && bash /tests/test.sh"
