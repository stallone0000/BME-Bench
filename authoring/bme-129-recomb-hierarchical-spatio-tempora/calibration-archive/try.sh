#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
docker run --rm --cpus=2 --memory=3g --network none -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/try.py:/try.py:ro" -v "$a/a-controls:/controls:ro" -e PYTHONPATH=/workspace:/tests bmebench-a-$id:dev sh -c "/$1/solve.sh && python3 /try.py $2"
