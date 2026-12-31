#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
task="$(realpath ../../tasks/"${PWD##*/}")"
tag=bmebench-a-bme-245-pnas-stim1-transmembrane-helix-dim:dev
name=sql-245-a-$$
cleanup_campaign() {
    docker rm -f "$name" >/dev/null 2>&1 || true
}
trap cleanup_campaign EXIT
trap 'exit 130' INT TERM HUP
mkdir -p receipts
for variant in "$@"; do
    setup=/solution/solve.sh
    tests=$task/tests
    solution=$task/solution
    check='python3 smoke.py >&2; bash /tests/test.sh >&2; cat /sys/fs/cgroup/memory.peak >&2; cat /logs/verifier/reward.txt >&2; cat /logs/verifier/results.json'
    case "$variant" in
        replay) solution=$PWD/r1/solution; check="python3 /controls/pilot_regression.py" ;;
        blind*) tests=$PWD/r1/tests ;;
        dev*) ;;
        fresh*) tests=$PWD/receipts/fresh-tests ;;
        audit*|pilot*) check="python3 /controls/$variant.py" ;;
        *) setup="/controls/$variant/solve.sh" ;;
    esac
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        --memory=3g --memory-swap=3g --network none --name "$name" \
        -v "$tests:/tests:ro" -v "$solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" "$tag" bash -ec "$setup; $check" \
        >"receipts/$variant.json" 2>"receipts/$variant.log" || { cat "receipts/$variant.log"; exit 1; }
    python3 - "$variant" <<'PY'
import json,sys
d=json.load(open('receipts/'+sys.argv[1]+'.json'))
print(sys.argv[1],d.get('counts'),d.get('meta'))
if 'cases' not in d: print(d)
for c in d.get('cases',[]):
 if 'headroom_pct' in c:print(c['name'],c['value'],c['headroom_pct'])
 elif not c['passed']:print(c)
PY
done
