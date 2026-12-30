#!/bin/bash
source "$(dirname "$0")/docker-env.sh"
container_run -v "$task/tests:/tests:ro" -v "$task/solution:/solution:ro" -v "$base:/private:ro" "$tag" bash -ec '
bash /solution/solve.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/workspace:/tests
python3 /private/counterfactual.py
'
