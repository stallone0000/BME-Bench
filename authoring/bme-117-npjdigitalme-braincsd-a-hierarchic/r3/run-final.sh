#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
id=$(basename "$PWD")
t="$PWD/../../tasks/$id"
python3 r3/freeze.py |tee r3/final/calibration.log
python3 audit_r3.py
docker build -t bmebench-a-$id:dev "$t/environment" >r3/final/build.log 2>&1
seed=$(python3 -c 'import secrets;print(secrets.randbits(32))')
echo "$seed" >r3/final/seed
for k in 1 2; do ./verify-r3.sh oracle "$seed" stress$k; done &
for k in 1 2; do ./verify-r3.sh oracle dev dev$k; done &
./verify-r3.sh feedback dev feedback &
./verify-r3.sh strong_competent_baseline dev strong &
for c in nop standalone_bypass decoupled_or_static; do ./verify-r3.sh "$c" dev "$c" >r3/final/"$c".log; done
wait
