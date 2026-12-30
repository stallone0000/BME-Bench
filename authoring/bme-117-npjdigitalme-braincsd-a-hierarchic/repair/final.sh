#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
id=$(basename "$PWD")
t="$(realpath ../../tasks/$id)"
python3 audit.py
docker build --network none -t bmebench-a-$id:dev "$t/environment" > repair/build.log 2>&1
docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}} {{json .Config}}' bmebench-a-$id:dev >>repair/build.log
for s in 7112901 503184251 64077513; do
 (for i in 1 2; do bash repair/run.sh verified-$s-$i "$s"; done) &
done
(for m in nop standalone_bypass decoupled_or_static strong_competent_baseline; do bash repair/run.sh "verified-$m" 7112901 "$m"; done) &
bash repair/run.sh verified-strong_b 7112901 strong_b &
wait
