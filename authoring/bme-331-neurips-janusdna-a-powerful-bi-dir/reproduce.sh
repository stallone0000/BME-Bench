#!/bin/bash
# Run from the private authoring directory or by absolute path.
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
tag=bmebench-a-$id:dev
name=sql-bme331-replay-$$
cleanup() {
  docker rm -f "$name" >/dev/null 2>&1 || true
  docker rmi -f "$tag" || true
}
trap cleanup EXIT
mkdir -p "$a/results"
docker build --network none -t "$tag" "$t/environment"
for mode in oracle-final1 oracle-final2 oracle-stress3a oracle-stress3b nop standalone_bypass decoupled_or_static strong_competent_baseline alignment; do
  extra=()
  if [[ $mode == oracle-stress* ]]; then
      extra=(-v "$a/fresh.py:/tests/grade.py:ro")
  fi
  args=(bash /controls/run "$mode")
  if [[ $mode == alignment ]]; then
      args=(bash -ec 'python3 /controls/alignment.py; /solution/solve.sh; python3 smoke.py')
  fi
  docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --memory=3g --memory-swap=3g --network none --name "$name" \
    -v "$t/tests:/tests:ro" "${extra[@]}" -v "$t/solution:/solution:ro" \
    -v "$a/a-controls:/controls:ro" "$tag" "${args[@]}" 2>&1 | tee "$a/results/$mode.log"
done
python3 "$a/report.py"
