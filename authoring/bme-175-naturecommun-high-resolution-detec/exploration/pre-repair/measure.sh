#!/bin/bash
set -eu
id=bme-175-naturecommun-high-resolution-detec
a=$PWD/authoring/$id
t=$PWD/tasks/$id
docker run --rm --network none --cpus 2 --memory=3g -v "$t/tests:/tests:ro" -v "${2:-$t/solution}:/solution:ro" -v "$a/measure.py:/measure.py:ro" bmebench-a-$id:dev bash -c "/solution/solve.sh && python3 /measure.py $1"
