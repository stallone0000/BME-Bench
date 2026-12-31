#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
a=$(realpath ..)
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
docker build -t "bmebench-a-$id:r1" "$t/environment"
trap 'docker rmi -f "bmebench-a-$id:r1" || true' EXIT
./check.sh
for control in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop event_agnostic; do
    ./verify.sh "$control" "rerun-$control"
done
for rep in 1 2; do
    ./verify.sh oracle "rerun-dev-$rep"
    ./verify.sh oracle "rerun-fresh-$rep" unseen
done
