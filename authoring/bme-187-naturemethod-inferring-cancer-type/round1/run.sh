#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
A=$PWD
T=$(realpath "../../tasks/$(basename "$A")")
image=bmebench-a-$(basename "$A"):r1
if [[ $1 = build ]];then docker build -t "$image" "$T/environment";exit;fi
variant=$1
label=$2
seed=${3:-48103}
tmp=$(mktemp -d)
name="review187-$$-$RANDOM"
cleanup(){
 docker rm -f "$name" >/dev/null 2>&1 || :
 rm -rf "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
mkdir -p results
tests="$T/tests"
if [[ $variant = replay ]];then
 tests=$(realpath "../../easy-pool/$(basename "$A")__round-0/tests")
 variant=r0_winner
fi
mounts=()
if [[ $variant == generate || $variant == audit ]]; then
 mounts+=(-v "$A:/audit:ro")
elif [[ $seed != 48103 ]]; then
 test -f "results/bank-$seed.py"
 mounts+=(-v "$A/results/bank-$seed.py:/tests/bank.py:ro")
fi
start=$(date +%s)
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --memory=3g --memory-swap=3g --network none \
 -v "$tests:/tests:ro" "${mounts[@]}" -v "$T/solution:/solution:ro" -v "$A/a-controls:/controls:ro" \
 -v "$tmp:/logs/verifier" "$image" \
 bash -ec 'case "$1" in
 oracle) bash /solution/solve.sh;;
 r0_winner) bash /controls/r0_winner/install.sh;;
 generate) PYTHONPATH=/tests OPENBLAS_NUM_THREADS=1 python3 /audit/generate.py "$2"; exit;;
 audit) bash /solution/solve.sh; python3 smoke.py; PYTHONPATH=/workspace:/tests python3 /audit/audit.py; exit;;
 *) bash "/controls/$1";;
 esac
 time bash /tests/test.sh
 cat /logs/verifier/reward.txt
 cat /sys/fs/cgroup/memory.peak' _ "$variant" "$seed" >"results/$label.log" 2>&1 || { tail -50 "results/$label.log"; exit 1; }
if [[ $variant = generate ]]; then cp "$tmp/bank.py" "results/$label.py";fi
echo "seed $seed full_seconds $(($(date +%s)-start))" >> "results/$label.log"
if [[ -f $tmp/results.json ]];then
 cp "$tmp/results.json" "results/$label.json"
 python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print(d["cases"][-min(2,len(d["cases"]))]);print([c for c in d["cases"] if not c["passed"]][:1])' "results/$label.json"
fi
tail -12 "results/$label.log"
