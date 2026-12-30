#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
bash run.sh 'bash /solution/solve.sh; OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:/tests python3 /private/development/r2/stats.py'
