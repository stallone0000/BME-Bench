#!/bin/bash
cd "$(dirname "$0")"
id=$(basename "$PWD")
t=$(realpath "../../tasks/$id")
docker run --rm --network none --cpus=2 --memory=3g --memory-swap=3g -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -v "$t/solution:/solution:ro" -v "$t/tests:/src:ro" -v "$PWD/evidence/r2:/devtest:ro" bmebench-a-$id:dev bash -ec 'cp -r /src /tests; sed -i s/68741/872913/ /tests/phantom.py; bash /solution/solve.sh; cp /devtest/$1.py optimize.py; shift; python3 -B /devtest/check.py "$@"' _ "$@"
