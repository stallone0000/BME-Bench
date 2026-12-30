#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
root=$(cd "$a/../.." && pwd)
task="$root/tasks/$id"
kind=$1
stream=$2
[[ "$stream" == dev || "$stream" == archive || "$stream" =~ ^[0-9]+$ ]] || exit 2
out="$a/r2-evidence/$3"
mkdir -p "$out"
tests=$task/tests
if [ "$stream" = archive ]; then
    tests=$root/easy-pool/${id}__round-1/tests
elif [ "$stream" != dev ]; then
    mkdir -p "$out/suite"
    cp "$tests/"* "$out/suite/"
    tests="$out/suite"
    sed -i "s/^seed = .*/seed = $stream/" "$tests/phantom.py"
fi
if [ "$kind" = oracle ]; then
    path=$task/solution
    setup='bash /entry/solve.sh && python3 smoke.py'
else
    path=$a/a-controls/$kind
    setup='bash /entry/run.sh'
fi
docker run --rm --network none --memory 4g --cpus 2 \
    -v "$tests:/tests:ro" -v "$out:/logs/verifier" -v "$path:/entry:ro" \
    "bmebench-a-$id:r2" bash -ec "$setup && bash /tests/test.sh && cat /logs/verifier/reward.txt" 2>&1 | tee "$out/run.log"
