#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")/..
id=$(basename "$(realpath "$a")")
t=$(realpath "$a/../../tasks/$id")
s=$t/solution
if test -d "$a/a-controls/$1"; then s="$a/a-controls/$1";fi
d="$a/gate121/$1"
mkdir -p "$d"
docker run --rm --network none --memory 3g --memory-swap 3g --cpus 2 -v "$t/tests:/source:ro" -v "$s:/solution:ro" -v "$d:/logs" bmebench-a-$id:dev bash -ec '
cp -r /source /tests
if [[ $1 == repeat* ]]; then sed -i s/813527/967143/ /tests/workloads.py; fi
if [[ $1 == fresh* ]]; then sed -i s/813527/20261230/ /tests/workloads.py; fi
bash /solution/solve.sh
/tests/test.sh
chmod -R a+rX /logs/verifier
' _ "$1" >"$d/run.log" 2>&1
cat "$d/verifier/reward.txt"
