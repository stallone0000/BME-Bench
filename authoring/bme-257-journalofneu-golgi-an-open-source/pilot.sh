#!/bin/bash
set -eo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
"$a/docker.sh" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/r1:/pilot:ro" "bmebench-a-$id:r1" bash -ec '/solution/solve.sh; python3 /pilot/pilot.py' | tee "$a/r1/$1.log"
