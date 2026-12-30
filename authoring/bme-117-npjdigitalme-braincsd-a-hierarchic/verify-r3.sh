#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
task="$a/../../tasks/$id"
out="$a/r3/final/$3"
mkdir -p "$out"
tests=$task/tests
if [[ $2 != dev ]]; then
    mkdir -p "$out/suite"
    cp "$tests/"* "$out/suite/"
    tests="$out/suite"
    sed -i "s/0x971befb7/$2/" "$tests/phantom.py"
fi
if [ "$1" = oracle ]; then
    path=$task/solution
    setup='bash /entry/solve.sh && python3 smoke.py'
else
    path=$a/a-controls/$1
    setup='bash /entry/run.sh'
fi
docker run --rm --network none --memory 3g --cpus 2 \
    -v "$tests:/tests:ro" -v "$out:/logs/verifier" -v "$path:/entry:ro" \
    "bmebench-a-$id:dev" bash -ec "$setup && bash /tests/test.sh && cat /logs/verifier/reward.txt" 2>&1 | tee "$out/run.log"
