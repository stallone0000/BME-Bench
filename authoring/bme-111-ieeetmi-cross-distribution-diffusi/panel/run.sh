#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$a/../../tasks/$id
name=$1
src=${2:-$t/solution}
mkdir -p "$name"
docker run --rm --network none --cpus 2 --cpuset-cpus 5-9,15-19 --memory 3g --memory-swap 3g -v "${3:-$t/tests}:/source:ro" -v "$src:/candidate:ro" -v "$PWD/$name:/logs" bmebench-a-$id:dev bash -ec '
cp -r /source /tests
if test -f /candidate/solve.sh; then bash /candidate/solve.sh; elif test -f /candidate/leapCT.py; then cp /candidate/*.py /workspace; fi
/tests/test.sh
chmod 755 /logs/verifier
chmod 644 /logs/verifier/*' > "$name.log" 2>&1
cat "$name/verifier/reward.txt"
