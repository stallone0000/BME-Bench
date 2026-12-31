#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
a=$(realpath ..)
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
img="bmebench-a-$id:r2"
(cd "$t" && sha256sum -c "$a/r2/freeze.sha256")
docker build -t "$img" "$t/environment" > build-final.log 2>&1
trap 'docker rmi -f "$img" >cleanup.log 2>&1 || true' EXIT
./check.sh
./witness.sh
for n in 1 2; do
    ./verify.sh oracle dev$n
    ./verify.sh oracle fresh$n "$PWD/fresh"
done
./control.sh r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop full_stream_only
./complete.sh
./verify.sh standalone_bypass detail_trace "$PWD/detail"
python3 report.py
