#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
seed=$(cat "$1.seed")
bash trial.sh oracle dev1 &
first=$!
bash trial.sh oracle fresh1 "$seed" &
second=$!
bash trial.sh r1_winner r1_winner &
winner=$!
bash smoke.sh > smoke.log 2>&1
for name in nop standalone_bypass; do bash trial.sh "$name" "$name"; done
wait "$first"
bash trial.sh oracle dev2 &
third=$!
wait "$second"
bash trial.sh oracle fresh2 "$seed" &
fourth=$!
wait "$third"
bash trial.sh local_unwrap local_unwrap &
localpid=$!
wait "$fourth"
bash trial.sh strong_competent_baseline strong_competent_baseline &
strong=$!
bash trial.sh decoupled_or_static decoupled_or_static
wait "$winner" "$localpid" "$strong"
