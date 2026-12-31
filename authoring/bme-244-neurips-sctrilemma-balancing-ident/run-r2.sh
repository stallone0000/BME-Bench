#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=bme-244-neurips-sctrilemma-balancing-ident
task=$(realpath "../../tasks/$id")
name=$1
suffix=$2
seed=${3:-}
if [[ $suffix = archived ]]; then task=$(realpath "../../easy-pool/${id}__round-1"); fi
out=$PWD/r2/$name-$suffix
mkdir -p "$out"
test ! -e "$out/results.json"
box="sql-244-r2-$name-$suffix-$$"
cleanup() { docker rm -f "$box" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$box" -v "$PWD/a-controls:/controls:ro" -v "$task/solution:/oracle:ro" -v "$task/tests:/source:ro" -v "$out:/logs/verifier" "bmebench-a-$id:r2" bash -ec '
mkdir -p /tests
cp /source/* /tests/
if [ -n "$2" ]; then sed -i "s/^SEED_MASTER = .*/SEED_MASTER = $2/" /tests/run_eval.py; fi
case "$1" in
 oracle) bash /oracle/solve.sh; python3 smoke.py ;;
 nop) bash /controls/nop.sh ;;
 r1_winner) cp /controls/r1_winner/vae.py panel/vae.py; python3 smoke.py ;;
 *) sed -i "/raise NotImplementedError/,$ d" panel/vae.py; cat "/controls/$1.py" >> panel/vae.py; python3 smoke.py ;;
esac
sha256sum panel/vae.py /tests/run_eval.py /tests/test.sh CONTRACT.md
grep "^SEED_MASTER =" /tests/run_eval.py
start=$(date +%s%N)
bash /tests/test.sh
echo wall_ms $((($(date +%s%N)-start)/1000000))
echo memory $(cat /sys/fs/cgroup/memory.peak)
cat /logs/verifier/reward.txt
' _ "$name" "$seed" 2>&1 | tee "$out/run.log"
python3 - "$out" <<'PY'
import json,sys
j=json.load(open(sys.argv[1]+'/results.json'))
print(j.get('resource_usage'),j['counts'])
for k,m in dict(**j.get('regime_scores',{}),Pooled=j.get('pooled_scores',{})).items():
 print(k,*['%.6f'%v for v in m.values()])
if not j.get('pooled_scores'): print(j['cases'][-1])
PY
