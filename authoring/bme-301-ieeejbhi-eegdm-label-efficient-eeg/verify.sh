#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath "../../tasks/$id")
img=bmebench-a-$id:dev
variant=$1
name=sql-301-$2-$$
tests=$task/tests
if [[ -n ${3:-} ]]; then
    tests=$(mktemp -d)
    cp "$task/tests/"*.{py,sh} "$tests/"
    sed -i "s/seed_salt: int = 20260301/seed_salt: int = $3/" "$tests/phantom_suite.py"
fi
cleanup(){
    docker rm -f "$name" >/dev/null 2>&1 || true
    if [[ $tests != "$task/tests" ]]; then rm -rf "$tests"; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
script="$PWD/a-controls/$variant.sh"
if [[ $variant == oracle ]]; then script="$task/solution/solve.sh"; fi
test -f "$script"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --memory=3g --memory-swap=3g --network=none --name "$name" \
    -v "$tests:/tests:ro" -v "$script:/install.sh:ro" "$img" bash -ec '
    bash /install.sh
    bash /tests/test.sh >&2
    cat /logs/verifier/results.json
    cat /sys/fs/cgroup/memory.peak >&2' > "runs/repair/$2.json" 2>"runs/repair/$2.log"
cat "runs/repair/$2.log"
