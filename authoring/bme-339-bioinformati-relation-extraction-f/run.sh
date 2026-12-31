#!/bin/bash
set -eu
cd "$(dirname "$0")"
D=$(basename "$PWD")
T=$(realpath ../../tasks/"$D")
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network=none --memory=3g --memory-swap=3g --name "sql-$D-${1//_/-}-$BASHPID" -v "$T/tests:/tests:ro" -v "$PWD/check_graph.py:/check_graph.py:ro" -v "$T/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" "bmebench-a-$D:dev" bash -ec '
case "$1" in
check) python3 /check_graph.py; exit;;
smoke) python3 smoke.py; /solution/solve.sh; python3 smoke.py; exit;;
oracle) /solution/solve.sh;;
*) bash "/controls/$1.sh";;
esac
if [ -z "${2-}" ]; then /tests/test.sh; else python3 -B /tests/verify.py "$2"; fi
' _ "$@"
