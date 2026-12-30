set -eu
id=${PWD##*/}
t=$(realpath ../../tasks/$id)
docker run --rm --network none --cpus 2 --memory 3g -v "$t/tests:/tests:ro" -v "$PWD/r2:/aux:ro" bmebench-a-$id:dev bash -ec '
cp /tests/reference.cpp src/NewtonSolver/NewtonSolver.cpp
./build.sh
PYTHONPATH=/tests:. python3 /aux/holdout.py "$(cat /aux/holdout.seed)"' >r2/holdout.json
