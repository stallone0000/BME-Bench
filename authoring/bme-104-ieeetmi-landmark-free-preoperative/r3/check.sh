#!/bin/bash
set -euo pipefail
id=bme-104-ieeetmi-landmark-free-preoperative
cd "$(dirname "$0")/../../.."
A=$PWD/authoring/$id
T=$PWD/tasks/$id
I=bmebench-a-$id:dev
cd "$A"
docker build -t "$I" "$T/environment" >r3/build.log 2>&1
docker image inspect --format '{{.Architecture}} {{index .Config "User"}} {{.Id}}' "$I" >r3/image.log
seed=$(cat r3/final.seed)
(
bash r3/run oracle dev
bash r3/run oracle repeat
) &
(
bash r3/run oracle unseen "$seed"
bash r3/run oracle unseen2 "$seed"
) &
(
bash r3/run harmonic-r3
bash r3/run harmonic-r3 fresh-exact "$seed"
) &
(
bash r3/run strong_competent_baseline
bash r3/run strong_competent_baseline fresh-strong "$seed"
) &
(
docker run --rm --network none --memory 3g --cpus 2 "$I" python3 smoke.py >r3/smoke.log
for m in nop standalone_bypass decoupled_or_static; do bash r3/run "$m"; done
) &
wait
docker run --rm --network none --memory 3g --cpus 2 -v "$T:/task:ro" -v "$A/r3:/run-data:ro" "$I" python3 /run-data/audit.py dev repeat unseen unseen2 nop standalone_bypass decoupled_or_static harmonic-r3 strong_competent_baseline fresh-exact fresh-strong | tee r3/audit.log
