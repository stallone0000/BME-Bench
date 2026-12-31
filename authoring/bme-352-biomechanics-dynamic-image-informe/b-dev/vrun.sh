#!/bin/bash
# usage: vrun.sh <solution_dir_or_->  : run hidden verifier in verify image with given files overlaid on /workspace
T=/data/shared/benchmarks/bme-bench/tasks/bme-352-biomechanics-dynamic-image-informe
NAME=bmeb352v_$$
OUT=${OUT:-/tmp/b352_logs_$$}; mkdir -p $OUT
SRC=$1
trap "docker rm -f $NAME >/dev/null 2>&1" EXIT
docker run --rm --name $NAME --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  -v $T/tests:/tests_src:ro -v $OUT:/logs/verifier ${SRC:+-v $SRC:/sol:ro} bmebench-b-bme-352-biomechanics-dynamic-image-informe:verify \
  bash -c 'if [ -d /sol ]; then cp -r /sol/. /workspace/; [ -x /sol/solve.sh ] && (cd /workspace && bash /sol/solve.sh >/dev/null 2>&1); fi; cp -r /tests_src /tests; bash /tests/test.sh'
echo "logs: $OUT"
