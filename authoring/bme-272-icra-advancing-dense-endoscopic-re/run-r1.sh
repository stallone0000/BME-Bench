#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
task=$(realpath "../../tasks/$(basename "$PWD")")
tag=bmebench-a-bme-272-icra-advancing-dense-endoscopic-re:r1
if [[ $1 == build ]]; then
 docker build --network none -t "$tag" "$task/environment" >runs/r1/build.log 2>&1
 exit
fi
name=sql-bme272-r1-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --cpuset-cpus=5-9,15-19 --network none --memory 3g --memory-swap 3g --name "$name" -v "$task/tests:/grader:ro" -v "$task/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" "$tag" bash -ec '
cp -r /grader /tests
case "$1" in
  oracle) bash /solution/solve.sh ;;
  smoke) python3 smoke.py; bash /solution/solve.sh; python3 smoke.py; exit ;;
  witness) cp /controls/r0_winner/*.py .; PYTHONPATH=/workspace:/tests timeout 180 python3 -B /controls/witness.py; exit ;;
  physics) PYTHONPATH=/workspace:/tests python3 -B /controls/physics.py; exit ;;
  pilot) bash /solution/solve.sh; PYTHONPATH=/workspace:/tests python3 -B /controls/pilot.py "$2"; exit ;;
  r0_winner|strong_competent_baseline) cp /controls/"$1"/*.py . ;;
  *) bash "/controls/$1.sh" ;;
esac
if [[ $2 != dev ]]; then
  [[ $2 =~ ^[0-9]+$ ]]
  sed -i "s/generate_suite(master_seed=31012721)/generate_suite(master_seed=$2)/" /tests/run_grader.py
fi
bash /tests/test.sh >&2
echo "peak=$(cat /sys/fs/cgroup/memory.peak)" >&2
cat /logs/verifier/results.json
' bash "$1" "${2:-dev}"
