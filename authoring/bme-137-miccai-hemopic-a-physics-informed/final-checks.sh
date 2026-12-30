#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
cd "$a"
python3 -B audit.py
docker build -t "bmebench-a-$id:dev" "$t/environment" > build.log 2>&1
bash validate.sh >validation.log 2>&1
controls() {
    for name in nop standalone_bypass decoupled_or_static strong_competent_baseline pointwise; do
        bash run.sh "$name" dev "$name"
    done
}
replay() {
    for round in 1 2; do
        bash run.sh oracle "$1" "$2-$round"
    done
}
controls & pid1=$!
replay 64713829 blind & pid2=$!
replay dev dev
wait "$pid1"
wait "$pid2"
python3 -B motion/report.py
docker rmi -f "bmebench-a-$id:dev" || true
