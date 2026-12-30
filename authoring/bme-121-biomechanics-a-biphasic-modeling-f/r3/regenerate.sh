#!/bin/bash
# From the authoring directory, write both verifier inputs to a new directory.
set -eu
id=${PWD##*/}
t=$(realpath ../../tasks/$id)
seed=${1:-811391}
[[ $seed =~ ^[0-9]+$ ]]
out=$(mktemp -d "$PWD/r3/regenerate.XXXXXX")
echo "$out"
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
  -v "$PWD/b-controls/solver.cpp:/reference.cpp:ro" -v "$t/tests:/suite:ro" \
  -v "$PWD/r3:/src:ro" -v "$out:/out" bmebench-a-$id:dev bash -ec '
cp -r /suite /tests
sed -i "s/811391/$1/" /tests/make.py
cp /reference.cpp src/NewtonSolver/NewtonSolver.cpp
if [ "$1" != 811391 ]; then
    sed -i "s/tol[*].1/tol/" src/NewtonSolver/NewtonSolver.cpp
fi
./build.sh
PYTHONPATH=. python3 /tests/make.py
cp /tests/cases.json /out/cases.json
if [ "$1" = 811391 ]; then
    cmp /out/cases.json /suite/cases.json
    sed "s/tol[*].1/tol/" /reference.cpp >src/NewtonSolver/NewtonSolver.cpp
    ./build.sh
fi
# Reuse the same seeded draws to recover the eleven initial parameters.
sed -i "/^    a=u(/i\    return m" /tests/make.py
PYTHONPATH=.:/tests:/src python3 /src/recompute.py "$1"
if [ "$1" = 811391 ]; then cmp /out/scales.json /suite/scales.json; fi' -- "$seed"
