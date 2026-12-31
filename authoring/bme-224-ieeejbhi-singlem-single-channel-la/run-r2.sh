#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
t=$(realpath "../../tasks/$id")
kind=$1
label=$2
name="sql-a224-$label-$$"
dest=$PWD/results/r2
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
tests=$t/tests
if [[ "$label" == replay ]]; then tests=$(realpath "../../easy-pool/${id}__round-1/tests"); fi
if [ -n "${3:-}" ]; then
 tests=$dest/$label-tests
 mkdir -p "$tests"
 cp "$t"/tests/* "$tests/"
 sed -i "s/seed=2026123102/seed=$3/" "$tests/grade.py"
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --gpus all --network none --memory=4g --memory-swap=4g --name "$name" \
 -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" \
 -v "$dest:/record" -v "$PWD/check-export.py:/export.py:ro" -v "$(realpath upstream-repo)/SingLEM/checkpoints/singlem_downstream_excluded.pt:/checkpoint.pt:ro" \
 "bmebench-a-$id:r2" timeout 600 bash -ec '
 case "$1" in
 oracle) /solution/solve.sh ;;
 smoke) /solution/solve.sh; PYTHONPATH=/workspace python3 /export.py; python3 smoke.py; exit ;;
 probe) /solution/solve.sh; PYTHONPATH=/workspace:/tests python3 /controls/probe.py; exit ;;
 *) bash /controls/"$1".sh ;;
 esac
 start=$SECONDS
 bash /tests/test.sh
 echo wall $((SECONDS-start))
 cp /logs/verifier/results.json "/record/$2.json"
 cp /logs/verifier/reward.txt "/record/$2.reward"
 echo cgroup_peak $(cat /sys/fs/cgroup/memory.peak)' -- "$kind" "$label" 2>&1 | tee "$dest/$label.log"
