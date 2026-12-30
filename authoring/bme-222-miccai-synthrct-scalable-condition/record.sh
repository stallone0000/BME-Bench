#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
TIMEFORMAT='elapsed %3R'
for run in "$@"; do
    suite=dev
    name=${run%%.*}
    if [[ $run == *.fresh.* ]]; then suite=$(cat independent.seed); fi
    if [[ $run == *.blind.* ]]; then suite=$(cat blind.seed); fi
    { time ./trial.sh "$name" "$suite"; } > "results/$run.log" 2>&1
    echo "$run"
    tail -4 "results/$run.log"
done
