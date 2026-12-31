#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
a=$PWD
t=$(realpath "../../tasks/$id")
name="sql-300-fix-$$"
out=$a/repair/$1
mkdir -p "$out"
rm -f "$out"/{results.json,reward.txt}
if [[ -n "${3:-}" ]]; then [[ "$3" =~ ^[0-9]+$ ]]; fi
trap 'docker stop -t 2 "$name" >/dev/null 2>&1 || true' INT TERM
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 -e OMP_WAIT_POLICY=PASSIVE --network none --memory=3g --memory-swap=3g --name "$name" \
 -v "$a/repair/original262/tests:/regression:ro" -v "$t/tests:/original:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$out:/logs/verifier" \
 "bmebench-a-$id:dev" bash -ec '
 cp -r /original /tests
 if [[ -n "${3:-}" ]]; then sed -i "s/master_seed: int = 20260300/master_seed: int = $3/" /tests/phantom_gen.py; fi
 case "$2" in
 physical) bash /solution/solve.sh; PYTHONPATH=/workspace:/tests python3 /controls/physical.py; exit ;;
 pilot) bash /solution/solve.sh; PYTHONPATH=/workspace:/tests python3 -u /controls/pilot.py "$3"; exit ;;
 regression)
    cp /regression/{worker_runner,phantom_gen}.py /tests/
    sed -i "s/596/262/g" /tests/verifier.py
    bash /solution/solve.sh ;;
 oracle) bash /solution/solve.sh ;;
 smoke) python3 smoke.py; bash /solution/solve.sh; python3 smoke.py; exit ;;
 *) bash /controls/"$2"/solve.sh ;;
 esac
 bash /tests/test.sh; cat /logs/verifier/reward.txt
 ' -- "$@"
