#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
id=$(basename "$PWD")
t=$PWD/../../tasks/$id
tag="bmebench-a-$id:r1"
docker build --network none -t "$tag" "$t/environment"
trap 'docker rmi -f "$tag" || true' EXIT
./differential1
./check original r0_winner
for n in 1 2; do
  ./check "dev$n" oracle
  ./check "fresh$n" oracle "$(cat holdout1.seed)"
done
for ctrl in nop standalone_bypass decoupled_or_static strong_competent_baseline adaptive_joint r0_winner; do
  ./check "$ctrl" "$ctrl"
done
./audit1
python3 verify1.py
