#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
root=$(dirname "$(dirname "$a")")
t=$root/tasks/$id
case "$1" in
archive) t=$root/easy-pool/${id}__round-0 ;;
esac
label=$1
shift
name="bme198-a-r1-$label-$$"
mkdir -p "$a/logs/$label"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
mounts=()
if [[ "$label" == fresh* || "$label" == holdout* || "$label" == pilot* ]]; then
    seed=fresh
    if [[ "$label" == pilot* ]]; then seed=pilot; fi
    if [[ "$label" == holdout* ]]; then seed=holdout; fi
    sed "s/^DEV_SEED = .*/DEV_SEED = $(cat "$a/logs/$seed.seed")/" "$t/tests/clinical_phantoms.py" > "$a/logs/$label/generator.py"
    mounts=(-v "$a/logs/$label/generator.py:/tests/clinical_phantoms.py:ro")
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    "${mounts[@]}" --name "$name" --network none --memory=3g --memory-swap=3g \
    -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" \
    -v "$a/logs/$label:/logs/verifier" -e PYTHONPATH=/workspace:/tests \
    "bmebench-a-$id:r1" timeout -k 5 600 "$@"
