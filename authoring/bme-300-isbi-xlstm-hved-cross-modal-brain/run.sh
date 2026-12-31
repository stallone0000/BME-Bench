#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
a=$PWD
t=$(realpath "../../tasks/$id")
name="sql-300-$1"
trap 'docker stop -t 2 "$name" >/dev/null 2>&1 || true' INT TERM
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name "$name" \
 -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" \
 "bmebench-a-$id:dev" bash -ec '
 case "$1" in
 oracle) bash /solution/solve.sh ;;
 smoke) python3 smoke.py; exit ;;
 *) bash /controls/"$1"/solve.sh ;;
 esac
 if [[ -n "${2:-}" ]]; then python3 -EsB /tests/grade.py "$2"; else bash /tests/test.sh; cat /logs/verifier/reward.txt; fi
 ' -- "$@"
