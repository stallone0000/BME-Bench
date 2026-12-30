#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
a=$(realpath ../..)
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
docker build --network none -t "bmebench-a-$id:dev" "$t/environment" >build.log 2>&1
bash controls.sh r0_winner b_strong &
bash controls.sh strong_competent_baseline decoupled_or_static nop standalone_bypass &
bash validate.sh &
bash run.sh mixed oracle &
wait
