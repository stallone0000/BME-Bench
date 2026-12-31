#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath "../../tasks/$id")
tag=bmebench-a-$id:dev
if [[ $1 == build ]]; then
 docker build --network none -t "$tag" "$task/environment" >runs/build.log 2>&1
 exit
fi
name=sql-bme272-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g --memory-swap 3g --name "$name" -v "$task/tests:/tests:ro" -v "$task/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" "$tag" bash -ec '
start=$SECONDS
case "$1" in
  oracle) bash /solution/solve.sh ;;
  smoke) python3 smoke.py; exit ;;
  geometry) python3 -IB /controls/check_geometry.py "$2"; exit ;;
  solved_smoke) bash /solution/solve.sh; python3 smoke.py; exit ;;
  *) bash "/controls/$1.sh" ;;
esac
bash /tests/test.sh "$2"
echo reward=$(cat /logs/verifier/reward.txt) elapsed=$((SECONDS-start)) peak=$(cat /sys/fs/cgroup/memory.peak)
' bash "$1" "${2:-dev}"
