#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
id=${PWD##*/}
task=../../tasks/$id
docker build -t "bmebench-a-$id:dev" "$task/environment" >repair/build.log 2>&1
bash validate.sh >repair/validation.log
for name in nop standalone_bypass decoupled_or_static previous_oracle strong_competent_baseline; do
    bash run-repair.sh "$name" dev "$name"
    test "$(cat repair/"$name"/reward.txt)" = 0.0
done
for suite in dev stress; do
    seed=dev
    if [[ $suite == stress ]]; then seed=37052691; fi
    for rep in 1 2; do
        bash run-repair.sh oracle "$seed" "$suite$rep"
        test "$(cat repair/"$suite$rep"/reward.txt)" = 1.0
    done
done
python3 -B repair/check_runs.py
python3 -B audit.py
