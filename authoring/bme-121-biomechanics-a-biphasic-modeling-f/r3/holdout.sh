set -eu
id=${PWD##*/}
t=$(realpath ../../tasks/$id)
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$PWD/b-controls/solver.cpp:/reference.cpp:ro" -v "$t/tests:/suite:ro" -v "$PWD/r3:/out" bmebench-a-$id:dev bash -ec '
sed "s/tol[*].1/tol/" /reference.cpp >src/NewtonSolver/NewtonSolver.cpp
./build.sh
cp -r /suite /tests
for pair in holdout:3710489; do
sed "s/811391/${pair#*:}/" /suite/make.py >/tests/make.py
PYTHONPATH=. python3 /tests/make.py
cp /tests/cases.json /out/${pair%:*}.json
done
PYTHONPATH=.:/suite python3 /out/holdout.py'
