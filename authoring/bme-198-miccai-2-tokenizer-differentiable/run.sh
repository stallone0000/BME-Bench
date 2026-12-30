#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
root=$(dirname "$(dirname "$a")")
t=$root/tasks/$id
case "$1" in
archive*) t=$root/easy-pool/${id}__round-1 ;;
esac
label=$1
shift
name="sql-bme198-a-r2-$label-$$"
mkdir -p "$a/logs/r2/$label"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
mounts=()
if [[ "$label" == archive* ]]; then mounts=(-v "$t/environment/codec/reader.py:/workspace/codec/reader.py:ro"); fi
if [[ "$label" == validation* || "$label" == fresh* || "$label" == holdout* || "$label" == pilot* ]]; then
    seed=fresh
    if [[ "$label" == validation* ]]; then seed=validation; fi
    if [[ "$label" == pilot* ]]; then seed=pilot; fi
    if [[ "$label" == holdout* ]]; then seed=holdout; fi
    sed "s/741235/$(cat "$a/logs/r2/$seed.seed")/" "$t/tests/hidden_phantoms.py" > "$a/logs/r2/$label/generator.py"
    mounts=(-v "$a/logs/r2/$label/generator.py:/tests/hidden_phantoms.py:ro")
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    "${mounts[@]}" --name "$name" --network none --memory=3g --memory-swap=3g \
    -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" \
    -v "$a/logs/r2/$label:/logs/verifier" -e PYTHONPATH=/workspace:/tests \
    "bmebench-a-$id:r2" timeout -k 5 620 "$@"
