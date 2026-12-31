#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath "../../tasks/$id")
mkdir -p runs/repair
docker build -q -t "bmebench-a-$id:dev" "$task/environment" > runs/repair/build.log
./checks.sh > runs/repair/checks.log
./compare.sh > runs/repair/equivalence.log 2>&1
for n in 1 2; do
    ./verify.sh oracle "dev$n"
done
for n in 1 2; do
    ./verify.sh oracle "fresh$n" "$(cat runs/repair/fresh.seed)"
done
