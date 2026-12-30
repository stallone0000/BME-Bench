#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
for suite in dev stress; do
    seed=dev
    if [[ $suite == stress ]]; then seed=37052691; fi
    bash run-repair.sh oracle "$seed" "timed-$suite"
    cat "repair/timed-$suite/cpu-stat"
    tail -c 130 "repair/timed-$suite/results.json"
done
bash repair/native.sh >repair/native.log 2>&1
