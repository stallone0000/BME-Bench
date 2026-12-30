#!/bin/bash
set -eu
dir="$(dirname "$(realpath "$0")")"
a="$(dirname "$dir")"
id="$(basename "$a")"
t="$(realpath "$a/../../tasks/$id")"
docker run --rm --network none --cpus 2 --memory 4g -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$dir/$1:/check.py:ro" "bmebench-a-$id:r1" bash -ec 'bash /solution/solve.sh; PYTHONPATH=/workspace:/tests python3 /check.py'
