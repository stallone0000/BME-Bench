#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
task="$(realpath ../../tasks/"${PWD##*/}")"
tag=bmebench-a-bme-245-pnas-stim1-transmembrane-helix-dim:r1
name=sql-245-a-$$
cleanup_campaign() {
    docker rm -f "$name" >/dev/null 2>&1 || true
}
trap cleanup_campaign EXIT
trap 'exit 130' INT TERM HUP
docker build -q -t "$tag" "$task/environment"
run_campaign() {
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        --memory=4g --memory-swap=4g --network none --name "$name" \
        -v "$task/tests:/tests:ro" -v "$task/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" "$tag" bash -ec "$1"
}
for variant in "$@"; do
    setup=/solution/solve.sh
    case "$variant" in
        witness) run_campaign "/controls/r0_winner/solve.sh; python3 /controls/r0_winner/witness.py" | tee results-r1/witness.log; continue ;;
        audit) run_campaign "$setup; python3 /controls/audit.py" | tee results-r1/audit.log; continue ;;
        dev*|pilot*) ;;
        fresh*) setup="$setup; cp -r /tests /tmp/validation; sed -i 's/^_MASTER_SEED = .*/_MASTER_SEED = $(cat unseen.seed)/' /tmp/validation/workload.py; sed -i 's@/tests/grade.py@/tmp/validation/grade.py@' /tmp/validation/test.sh" ;;
        *) setup="/controls/$variant/solve.sh" ;;
    esac
    grader=/tests/test.sh
    if [[ "$variant" = fresh* ]]; then grader=/tmp/validation/test.sh; fi
    run_campaign "$setup; python3 smoke.py >&2; bash $grader; cat /sys/fs/cgroup/memory.peak >&2; cat /logs/verifier/results.json" > "results-r1/$variant.json" 2>"results-r1/$variant.log" || { cat "results-r1/$variant.log"; exit 1; }
    python3 - "$variant" <<'PY'
import json,sys
d=json.load(open('results-r1/'+sys.argv[1]+'.json'))
print(sys.argv[1],d['reward'],d['counts'],d.get('timing'),d.get('memory'))
for c in d['cases'][:8]:
 if not c['passed']:print(c['name'],c['detail'])
metrics=d.get('metrics',{})
for label,row in [('pooled',metrics.get('pooled',{})),*metrics.get('regimes',{}).items()]:
 print(label,*['%.7f'%m['value'] for m in row.values()])
PY
done
