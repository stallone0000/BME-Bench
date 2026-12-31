#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p results
for control in smoke nop standalone_bypass strong_competent_baseline decoupled_or_static; do
    ./run.sh "$control" > "results/$control.log" 2>&1
    tail -7 "results/$control.log"
done
for set in dev fresh; do
    opts=()
    if [[ $set == fresh ]];then opts=(81264731); fi
    for trial in 1 2; do
        ./run.sh oracle "${opts[@]}" > "results/$set$trial.log" 2>&1
        tail -7 "results/$set$trial.log"
    done
done
