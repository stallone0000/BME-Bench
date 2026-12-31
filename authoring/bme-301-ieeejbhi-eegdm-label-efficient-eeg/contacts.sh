#!/bin/bash
set -eu
cd "$(dirname "$0")"
task=$(realpath "../../tasks/$(basename "$PWD")")
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --memory=3g --memory-swap=3g --network=none --name sql-301-contacts-$$ -e PYTHONPATH=/workspace:/tests \
    -v "$task/tests:/tests:ro" -v "$task/solution:/solution:ro" -v "$PWD/contacts.py:/contacts.py:ro" "bmebench-a-$(basename "$PWD"):dev" bash -ec '/solution/solve.sh; python3 -u /contacts.py'
