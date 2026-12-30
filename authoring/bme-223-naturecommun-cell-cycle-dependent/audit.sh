#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=bme-223-naturecommun-cell-cycle-dependent
tag=bmebench-a-$id:dev
t=$(realpath "../../tasks/$id")
name=sql-223-a-audit-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none -i --memory=3g --memory-swap=3g --name "$name" \
  -v "$t/solution:/solution:ro" -v "$PWD/audit.cpp:/workspace/audit.cpp:ro" \
  -v "$PWD/b-controls/r2/ref_exact_genome.cpp:/workspace/ref.cpp:ro" \
  -v "$PWD/r2-before-repair/solution:/old:ro" -v "$PWD/repair/relay524.in:/case:ro" \
  "$tag" bash -es <<'INNER' 2>&1 | tee repair/audit.log
ulimit -c 0
ulimit -v 2097152
cat /old/model.inc /old/marginal.inc > old.cpp
g++ -std=c++17 -O3 main.cpp old.cpp -o old
./old </case >/dev/null || rc=$?
test "${rc:-0}" = 134
/solution/solve.sh
python3 smoke.py
g++ -std=c++17 -O3 audit.cpp -o audit
./audit
g++ -std=c++17 -O3 main.cpp ref.cpp -o ref
./ref </case >expected
for variant in normal split; do
  if [ "$variant" = split ]; then
    sed -i 's/tableBudget=128ULL<<20/tableBudget=64ULL<<10/; /support=move(model.original/i\        cerr<<"split "<<v<<endl;' genome.cpp
  fi
  g++ -std=c++17 -O3 main.cpp genome.cpp -o check
  ./check </case >"$variant" 2>"$variant.log"
done
test -s split.log
wc -l split.log
python3 - <<'PY'
def read(p):
    return [list(map(float,line.split())) for line in open(p)]
ref=read('expected')
assert len(ref)==12
for variant in ('normal','split'):
    data=read(variant)
    assert list(map(len,data))==list(map(len,ref))
    diff=max(abs(x-y) for r,s in zip(data,ref) for x,y in zip(r,s))
    print(variant,len(data),'rows, max error vs independent solver',diff)
    assert diff<1e-10
PY
INNER
