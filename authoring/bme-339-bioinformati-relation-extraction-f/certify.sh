#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
D=$(basename "$PWD")
T=$(realpath ../../tasks/"$D")
docker build -t bmebench-a-$D:dev "$T/environment"
./run.sh smoke | tee smoke.log
(
for i in 1 2; do
    ./run.sh oracle | tee "dev$i.log"
    grep -qx '1.0' "dev$i.log"
done
) &
dev=$!
(
for i in 1 2; do
    ./run.sh oracle "$(cat blind.seed)" | tee "blind$i.log"
done
) &
blind=$!
wait "$dev"
wait "$blind"
