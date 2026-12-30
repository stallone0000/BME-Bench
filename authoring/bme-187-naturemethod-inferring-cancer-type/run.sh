#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
A=$PWD
id=$(basename "$A")
T=$(realpath "../../tasks/$id")
image=bmebench-a-$id:r2
if [[ $1 = build ]];then docker build -t "$image" "$T/environment";exit;fi
variant=$1
label=$2
seed=${3:-dev}
tmp=$(mktemp -d)
name="sql-a187-$$-$RANDOM"
cleanup(){
 docker rm -f "$name" >/dev/null 2>&1 || :
 rm -rf "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
mkdir -p results
tests="$T/tests"
mounts=()
if [[ $variant = replay ]];then
 tests=$(realpath "../../easy-pool/${id}__round-1/tests")
 variant=r1_winner
elif [[ $variant == generate || $variant == support || $variant == audit ]];then
 mounts+=(-v "$A:/audit:ro" -v "$(realpath "../../easy-pool/${id}__round-0/tests"):/generators:ro")
elif [[ $seed != dev ]]; then
 test -f "results/$seed.json.gz"
 mounts+=(-v "$A/results/$seed.json.gz:/tests/workloads.json.gz:ro")
fi
start=$(date +%s)
timeout -k 10 630 docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --memory=4g --memory-swap=4g --network none \
 -v "$tests:/tests:ro" "${mounts[@]}" -v "$T/solution:/solution:ro" -v "$A/a-controls:/controls:ro" \
 -v "$tmp:/logs/verifier" "$image" \
 bash -ec 'case "$1" in
 oracle) bash /solution/solve.sh;;
 generate) PYTHONPATH=/tests:/generators OPENBLAS_NUM_THREADS=1 python3 /audit/generate.py "$2"; exit;;
 support) bash /controls/r1_winner/install.sh; PYTHONPATH=/workspace:/tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 /audit/support.py; exit;;
 audit) bash /solution/solve.sh; python3 smoke.py; PYTHONPATH=/workspace:/tests OPENBLAS_NUM_THREADS=1 python3 /audit/audit.py; exit;;
 *) bash "/controls/$1/install.sh";;
 esac
 time bash /tests/test.sh
 cat /logs/verifier/reward.txt
 cat /sys/fs/cgroup/memory.peak' _ "$variant" "$seed" >"results/$label.log" 2>&1 || { tail -50 "results/$label.log"; exit 1; }
if [[ $variant = generate ]]; then cp "$tmp/workloads.json.gz" "results/$label.json.gz";fi
echo "seed $seed full_seconds $(($(date +%s)-start))" >> "results/$label.log"
if [[ -f $tmp/results.json ]];then
 cp "$tmp/results.json" "results/$label.json"
 python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print(d["counts"]);print([c for c in d["cases"] if not c["passed"]][:1])' "results/$label.json"
fi
tail -12 "results/$label.log"
