#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")/.." && pwd)
id=$(basename "$a")
t="$a/../../tasks/$id"
out="$a/pulse/${subdir:-}/$1"
mkdir -p "$out/logs/verifier"
cmd='bash /tests/test.sh'
args=()
case $1 in
nop) ;;
standalone_bypass|decoupled_or_static|strong_competent_baseline) args=(-v "$a/a-controls/pulse/$1/leapCT.py:/workspace/leapCT.py:ro");;
*) cmd="bash /solution/solve.sh && $cmd";;
esac
time docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "${2:-$t/tests}:/hidden:ro" -v "$t/solution:/solution:ro" -v "$out/logs:/logs" "${args[@]}" bmebench-a-$id:dev bash -ec "cp -r /hidden /tests; $cmd"
cat "$out/logs/verifier/reward.txt"
