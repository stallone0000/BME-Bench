#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$(dirname "$PWD")")
docker run --rm --network none --memory=3g --cpus=2 -v "$PWD/../../../tasks/$id/tests:/tests:ro" -v "$PWD/robust/solution:/solution:ro" bmebench-a-$id:dev bash -ec '
bash /solution/solve.sh >/dev/null
g++ -O3 -std=c++17 -DAUDIT -I. driver.cpp seed.o pe.o /tests/audit.cpp bwt.o kalloc.o -o audit
for seed in 347817 38749068 82073659 29477212; do
PYTHONPATH=/tests python3 -B -c "import panels,sys; panels.seed=$seed; panels.generate(10,sys.stdout)" > in
./mapper <in >out
./audit out <in
done'
