#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath "../../tasks/$id")
tag=bmebench-a-$id:dev
mkdir -p runs/repair
if [[ $1 == build ]]; then
 docker build --network none -t "$tag" "$task/environment" >runs/repair/build.log 2>&1
 exit
fi
name=sql-bme272-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g --memory-swap 3g --name "$name" -v "$task/tests:/grader:ro" -v "$task/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" "$tag" bash -ec '
case "$1" in
  oracle) bash /solution/solve.sh ;;
  smoke) python3 smoke.py; exit ;;
  geometry) PYTHONPATH=/workspace:/grader python3 /controls/check_geometry.py "$2"; exit ;;
  diagnostic) bash /solution/solve.sh; PYTHONPATH=/workspace:/grader python3 /controls/diagnostic.py; exit ;;
  regression) bash /solution/solve.sh; python3 smoke.py; PYTHONPATH=/workspace python3 /controls/regression.py; exit ;;
  *) bash "/controls/$1.sh" ;;
esac
cp -r /grader /tests
if [[ $2 != dev ]]; then
  [[ $2 =~ ^[0-9]+$ ]]
  sed -i "s/generate_suite(master_seed=20260729)/generate_suite(master_seed=$2)/" /tests/run_grader.py
fi
bash /tests/test.sh
echo "peak=$(cat /sys/fs/cgroup/memory.peak)" >&2
cat /logs/verifier/results.json
' bash "$1" "${2:-dev}"
