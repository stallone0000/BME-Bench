#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$(dirname "$PWD")")
docker build -t bmebench-a-$id:dev ../../../tasks/$id/environment >release/build.log 2>&1
(
 ./release.sh oracle dev1
 ./release.sh oracle dev2
 ./release.sh greedy greedy
 ./release.sh adaptive adaptive
) &
one=$!
(
 ./release.sh oracle unseen1 "$(cat release/unseen)"
 ./release.sh oracle unseen2 "$(cat release/unseen)"
 ./release.sh joint joint
 ./release.sh tv tv
) &
two=$!
(
 for k in nop standalone-bypass naive strong-competent-baseline; do ./release.sh "$k" "$k"; done
) &
three=$!
(
 for k in budgeted conservative; do ./release.sh "$k" "$k"; done
) &
four=$!
wait $one
wait $two
wait $three
wait $four
