#!/bin/bash
# usage: drun.sh <cmd...>  (runs in base image with tests at /tests, b-dev at /dev0, env at /env)
T=/data/shared/benchmarks/bme-bench/tasks/bme-352-biomechanics-dynamic-image-informe
D=/data/shared/benchmarks/bme-bench/authoring/bme-352-biomechanics-dynamic-image-informe
exec timeout ${TMO:-1800} docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1 \
  -v $T/tests:/tests -v $D/b-dev:/dev0 -v $T/environment:/env:ro -v $D/b-controls:/ctl -w /dev0 bmebench-base-physics-robotics:arm64 "$@"
