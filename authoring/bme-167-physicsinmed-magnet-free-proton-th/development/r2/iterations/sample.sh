#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
bash run.sh 'cp -r /tests /tmp/alt
sed -i "s/^SEED_OFFSET = 0$/SEED_OFFSET = 26571122/" /tmp/alt/hidden_cases.py
bash /solution/solve.sh; OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:/tmp/alt python3 /private/development/r2/sample.py'
