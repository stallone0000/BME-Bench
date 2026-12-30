#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")/.." && pwd)
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm --network none --memory 3g --cpus 2 -v "$a/a-controls/standalone_bypass:/solution:ro" -v "$t/tests:/tests:ro" -v "$a/r1/verify.py:/probe.py:ro" bmebench-a-$id:r1 bash -ec 'bash /solution/solve.sh; PYTHONPATH=/workspace python3 /probe.py'
