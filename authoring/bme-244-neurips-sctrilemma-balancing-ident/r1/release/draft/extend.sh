#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=bme-244-neurips-sctrilemma-balancing-ident
task=$(realpath "../../tasks/$id")
if [[ $1 == r0_winner && $2 == archived ]]; then task=$(realpath "../../easy-pool/${id}__round-0"); fi
name=$1
suffix=$2
seed=${3:-}
out=$PWD/r1/$name-$suffix
mkdir -p "$out"
test ! -e "$out/results.json" || { echo "Use a new evidence suffix"; exit 1; }
box="sql-244-r1-$name-$suffix-$$"
cleanup() { docker rm -f "$box" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$box" -v "$PWD/a-controls:/controls:ro" -v "$task/solution:/oracle:ro" -v "$task/tests:/source:ro" -v "$PWD/r1/expanded:/extra:ro" -v "$out:/logs/verifier" "bmebench-a-$id:r1" bash -ec '
mkdir -p /tests
cp /source/* /tests/
cp /extra/run_eval.py /tests/
if [ -n "$2" ]; then sed -i "s/^SEED = .*/SEED = $2/" /tests/run_eval.py; fi
case "$1" in
 oracle) bash /oracle/solve.sh; python3 smoke.py ;;
 nop) bash /controls/nop.sh ;;
 standalone_bypass)
   cp /controls/standalone_bypass.py /workspace/
   sed "s/p,h = model.intervene/from standalone_bypass import intervene\np,h = intervene/" smoke.py > /workspace/standalone_smoke.py
   python3 /workspace/standalone_smoke.py ;;

 r0_winner) cp /controls/r0_winner/vae.py panel/vae.py; python3 smoke.py ;;
 *) sed -i "/raise NotImplementedError/,$ d" panel/vae.py; cat "/controls/$1.py" >> panel/vae.py ;;
esac
sha256sum panel/vae.py /tests/run_eval.py
start=$(date +%s)
bash /tests/test.sh
echo wall $(($(date +%s)-start))
echo memory $(cat /sys/fs/cgroup/memory.peak)
cat /logs/verifier/reward.txt
' _ "$name" "$seed" 2>&1 | tee "$out/run.log"
python3 - "$out" <<'PY'
import json,sys
j=json.load(open(sys.argv[1]+'/results.json'))
print(j.get('resource_usage'),j['counts'])
for k,m in dict(**j.get('regimes',{}),pooled=j.get('pooled',{})).items():
 print(k,*['%.5f'%m[x] for x in ['Identity','State','Context','Expression','Contrast'] if x in m])
if not j.get('pooled'): print(j['cases'][-1])
PY
