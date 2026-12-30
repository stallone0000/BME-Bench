#!/bin/bash
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
p=$PWD/$1
shift
docker run --rm -e SEED --network none --cpus 2 --cpuset-cpus 5-9,15-19 --memory 3g -v "$t/tests:/tests:ro" -v "$p:/solution:ro" -v "$PWD/probe.py:/probe.py:ro" bmebench-a-$id:dev bash -ec 'bash /solution/solve.sh; cp /tests/scans.py .; sed -i "s/603710+/${SEED:-603710}+/" scans.py; PYTHONPATH=/workspace:/tests python3 /probe.py "$@"' -- "$@"
