#!/usr/bin/env bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
name=sql-270-$$
dest=$a/repair/$2
mkdir -p "$dest"
if [[ -e "$dest/results.json" ]]; then mv "$dest/results.json" "$dest/previous.json"; fi
if [[ -e "$dest/reward.txt" ]]; then mv "$dest/reward.txt" "$dest/previous.txt"; fi
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --name "$name" --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network=none \
    -v "$t/tests:/original:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$dest:/logs/verifier" "bmebench-a-$id:dev" bash -ec '
mkdir /tests
cp /original/*.py /original/test.sh /tests/
ln -s /original/data /tests/data
sed -i "s/731000 + r_idx/$2 + r_idx/" /tests/fixtures.py
if [[ "$1" = oracle ]]; then /solution/solve.sh; else bash /controls/"$1".sh; fi
start=$(date +%s.%N)
/tests/test.sh
echo "$start $(date +%s.%N)"
cat /sys/fs/cgroup/memory.peak' -- "$1" "${3:-731000}" | tee "$dest/run.log"
