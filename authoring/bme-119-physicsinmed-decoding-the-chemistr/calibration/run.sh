#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$a/../../tasks/$id
if [[ $1 == generate ]]; then
 docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/fresh:/gen" -w /gen bmebench-a-$id:dev python3 -B model.py
 exit
fi
tests=$t/tests
[[ $1 == frozen ]] || tests=$PWD/$1
control=$a/a-controls/$2
apply=apply.sh
if [[ $2 == oracle ]]; then control=$t/solution; apply=solve.sh; fi
out=$PWD/$1-$2-$3
mkdir -p "$out"
time docker run --rm --network none --cpus 2 --memory 3g -v "$tests:/tests:ro" -v "$out:/logs" -v "$control:/control:ro" bmebench-a-$id:dev bash -ec "bash /control/$apply; bash /tests/test.sh; cat /logs/verifier/reward.txt; cat /sys/fs/cgroup/memory.peak || true"
