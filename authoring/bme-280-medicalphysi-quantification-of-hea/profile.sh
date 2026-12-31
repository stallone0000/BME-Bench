#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
tag=bmebench-a-$id:dev
name=sql-bme280-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "$name" -v "$PWD:/private:ro" -v "$PWD/../../tasks/$id/solution:/solution:ro" "$tag" bash -ec '
case "$1" in
 oracle) bash /solution/solve.sh; python3 smoke.py;;
 standalone_bypass) cp /private/a-controls/standalone_bypass.py ./standalone.py;;
 nop) ;;
 *) cat /private/a-controls/"$1".py >>helpers.py;;
esac
PYTHONPATH=/workspace python3 -m cProfile -s tottime /private/small.py
' bash "$@"
