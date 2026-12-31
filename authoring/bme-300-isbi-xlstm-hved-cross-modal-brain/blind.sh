#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
seed=$(cat repair/holdout.seed)
for iteration in 1 2; do
    ./run.sh "blind$iteration" oracle "$seed"
done
