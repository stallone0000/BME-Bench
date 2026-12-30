#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")"; pwd)
id=${a##*/}
t=$(realpath "$a/../../tasks/$id")
docker run --rm --network none --cpus 2 --memory 3g -v "$t/tests:/tests:ro" -v "$t/solution:/candidate:ro" -v "$a/diagnostic.py:/diagnostic.py:ro" "bmebench-a-$id:dev" bash -ec 'bash /candidate/solve.sh; PYTHONPATH=/workspace:/tests python3 -u /diagnostic.py "$@"' _ "$@"
