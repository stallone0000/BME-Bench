#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
trap 'docker rmi -f "bmebench-a-$id:r2" || true' EXIT
"$a/build2"
TESTDIR="$(realpath "$a/../../easy-pool/${id}__round-1/tests")" "$a/check2" original r1_winner
for control in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop; do
    "$a/check2" "$control" "$control"
done
for n in 1 2; do
    "$a/check2" "dev$n" oracle
    "$a/check2" "fresh$n" oracle "$(cat "$a/holdout2.seed")"
done
for run in population population2 transfer transfer2; do
    TESTDIR="$a/runs/r2/${run%2}/tests" "$a/check2" "$run" oracle
done
"$a/diag2" audit2.py "$(cat "$a/holdout2.seed")"
"$a/diag2" diff2.py
python3 "$a/verify2.py"
