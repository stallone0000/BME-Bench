#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath ../../tasks/$id)
for seed in 815039 2439071 992443 3765214 6049817 9017389 15816713 21734261 30887173 47891537; do
 sed "s/815039+s/$seed+s/" "$task/tests/bench.py" > "results/r3/physics$seed.py"
 docker run --rm --network none --memory 3g --cpus 2 -v "$PWD/results/r3/physics$seed.py:/tests/bench.py:ro" -v "$PWD/b-controls/r2/audit.py:/audit.py:ro" bmebench-a-$id:dev python3 /audit.py
done
