#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$(dirname "$PWD")")
docker build -t bmebench-a-$id:dev ../../../tasks/$id/environment >final-build.log 2>&1
(
 ./final-run.sh oracle dev1
 ./final-run.sh oracle dev2
 ./final-run.sh greedy greedy
 ./final-run.sh adaptive adaptive
) &
one=$!
(
 ./final-run.sh oracle fresh1 "$(cat fresh)"
 ./final-run.sh oracle fresh2 "$(cat fresh)"
 ./final-run.sh joint joint
 ./final-run.sh tv tv
) &
two=$!
(
 for k in nop standalone-bypass naive strong-competent-baseline; do ./final-run.sh "$k" "$k"; done
) &
three=$!
(
 for k in budgeted conservative; do ./final-run.sh "$k" "$k"; done
) &
four=$!
wait $one
wait $two
wait $three
wait $four
