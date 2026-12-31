#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
id=bme-251-miccai-mind-the-detail-uncovering
a=$PWD/authoring/$id
t=$PWD/tasks/$id
"$a/r1/docker.sh" "bash /solution/solve.sh; OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 /cal.py $*" -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$a/r1/cal.py:/cal.py:ro"
