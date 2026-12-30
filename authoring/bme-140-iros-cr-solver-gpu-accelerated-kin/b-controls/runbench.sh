#!/bin/bash
# usage: runbench.sh VARIANTDIR [ids]
d=$(readlink -f $1); mkdir -p $d/out
docker run --rm --network=none --cpus=8 -e NP=${NP:-6} -e OPENBLAS_NUM_THREADS=1 -v /data/shared/benchmarks/bme-bench/tasks/bme-140-iros-cr-solver-gpu-accelerated-kin/tests:/tests:ro -v $d:/workspace:ro -v $d/out:/out -v $PWD:/b:ro bmebench-b-bme-140-iros-cr-solver-gpu-accelerated-kin:verify python3 /b/bench.py x $2
