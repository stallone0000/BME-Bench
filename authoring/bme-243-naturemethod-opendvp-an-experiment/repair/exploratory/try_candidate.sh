#!/bin/bash
set -euo pipefail
id=bme-243-naturemethod-opendvp-an-experiment
a=$(dirname "$(realpath "$0")")
t=$(realpath "$a/../../tasks/$id")
image=bmebench-a-$id:dev
name=sql-243-$$
offset=${2:-0}
[[ $offset =~ ^[0-9]+$ ]] || exit 2
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --name "$name" --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g -v "$t/tests:/mnt/check:ro" -v "$a/repair/v13:/solution:ro" -v "$a/a-controls:/controls:ro" "$image" bash -ec '
cp -r /mnt/check /tests
if [ "$1" = oracle ]; then bash /solution/solve.sh; else bash "/controls/$1.sh" >&2; fi
if [ "$2" != 0 ]; then
    grep -Fq "truth, payload = generate_assay(r_idx, rep)" /tests/grade.py
    sed -i "s/generate_assay(r_idx, rep)/generate_assay(r_idx, rep, seed_offset=$2)/" /tests/grade.py
    grep -Fq "seed_offset=$2)" /tests/grade.py
fi
bash /tests/test.sh >&2
cat /logs/verifier/results.json
cat /logs/verifier/reward.txt /sys/fs/cgroup/memory.peak >&2
' _ "$1" "$offset"
