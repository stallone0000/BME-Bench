#!/bin/bash
set -eu
a=$(dirname "$(cd "$(dirname "$0")" && pwd)")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm -i --network none --cpus=2 --memory=3g --memory-swap=3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" bmebench-a-$id:r2 bash -c 'bash /solution/solve.sh; python3 -B -' < "$a/r2/tuneA.py"
