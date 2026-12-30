#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm --memory 3g --cpus 2 --network none -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$PWD/physics.py:/physics.py:ro" -e PYTHONPATH=/workspace:/tests bmebench-a-$id:dev bash -ec 'bash /solution/solve.sh; python3 /physics.py' >physics.log
cat physics.log
