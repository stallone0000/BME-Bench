#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
id=bme-318-medicalimage-a-latent-ode-approach
t="$(realpath "../../tasks/$id")"
tag=bmebench-a-$id:r1
name=sql-bme318-r1-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
label=$1
seed=$2
algo=$3
tests=$t/tests
if [[ $seed == archived ]]; then tests="$(realpath "../../easy-pool/${id}__round-0/tests")"; fi
if [[ $algo == oracle ]]; then src=$t/solution; install=solve.sh; else src=$PWD/a-controls/$algo; install=install.sh; fi
start=$(date +%s)
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "$name" -v "$src:/control:ro" -v "$tests:/payload:ro" "$tag" bash -ec "
cp -r /payload /tests
if [[ $seed != archived && $seed != default ]]; then sed -i 's/^MASTER_SEED = .*/MASTER_SEED = $seed/' /tests/verify_submission.py; fi
bash /control/$install >&2
if [[ $algo == oracle ]]; then python3 smoke.py >&2; fi
bash /tests/test.sh >&2
cat /logs/verifier/results.json
echo reward \$(cat /logs/verifier/reward.txt) >&2
echo peak \$(cat /sys/fs/cgroup/memory.peak) >&2" > "r1/$label.json" 2>"r1/$label.log"
echo "wall $(($(date +%s)-start)) seed $seed algo $algo" >> "r1/$label.log"
cat "r1/$label.log"
tail -46 "r1/$label.json"
