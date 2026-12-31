#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
r=$PWD
a=$(dirname "$r")
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:dev
variant=$1
suite=$2
out=$r/results/$3
mkdir -p "$out"
case $variant in
 oracle) vol=$t/solution;;
 trial-*) vol=$r/$variant;;
 *) vol=$a/a-controls/$variant;;
esac
extra=()
case "$suite" in
 dev) tests=$t/tests;;
 frozen) tests=$r/frozen; extra=(-v "$r/frozen-contract.md:/workspace/CONTRACT.md:ro");;
 *) tests=$r/$suite;;
esac
name=sql-bme311-$3
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' INT TERM
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --memory=3g --memory-swap=3g --network none \
 "${extra[@]}" -v "$tests:/tests:ro" -v "$vol:/solution:ro" -v "$out:/logs/verifier" "$tag" bash -ec '
    bash /solution/solve.sh
    python3 smoke.py
    bash /tests/test.sh
    echo peak $(cat /sys/fs/cgroup/memory.peak)
    cat /logs/verifier/reward.txt' >"$out/console.log" 2>&1
cat "$out/console.log"
