#!/bin/bash
set -eu
id=bme-309-medicalimage-phive-a-physics-infor
a=$PWD/authoring/$id
t=$PWD/tasks/$id
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g -v "$a:/devdata:ro" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -e PYTHONPATH=/workspace:/tests bmebench-a-$id:dev bash -c "bash /devdata/a-controls/strong_competent_baseline/apply.sh && python3 /devdata/dev.py $1 $2"
