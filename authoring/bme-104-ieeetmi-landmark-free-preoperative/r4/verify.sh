#!/bin/bash
set -eu
id=bme-104-ieeetmi-landmark-free-preoperative
cd "$(dirname "$0")/../../.."
export a=$PWD/authoring/$id t=$PWD/tasks/$id img=bmebench-a-$id:dev
cd "$a"
docker build -t "$img" "$t/environment" >r4/final-build.log 2>&1
docker image inspect -f '{{.Architecture}} {{index .Config "User"}} {{.Id}}' "$img" >r4/image.log
docker run --rm --network none --memory 3g --cpus 2 "$img" bash -ec 'id -u; python3 smoke.py' >r4/smoke.log
seed=$(cat r4/fresh.seed)
(bash r4/run oracle final-dev && bash r4/run oracle final-repeat) &
(bash r4/run oracle final-fresh "$seed" && bash r4/run oracle final-fresh2 "$seed") &
for mode in strong_competent_baseline harmonic-b3 three-probe; do bash r4/run "$mode" "final-$mode" & done
(for mode in nop standalone_bypass decoupled_or_static; do bash r4/run "$mode" "final-$mode"; done) &
bash r4/floor.sh 718419 "$seed" >r4/final-floor.log &
wait
