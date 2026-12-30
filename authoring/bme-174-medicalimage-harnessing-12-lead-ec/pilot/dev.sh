#!/bin/bash
set -eu
a=$(dirname "$(dirname "$(realpath "$0")")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a:/devbench:ro" "bmebench-a-$id:dev" bash -c "${1:-/solution/solve.sh} && python3 /devbench/pilot/dev.py ${2:-10}"
