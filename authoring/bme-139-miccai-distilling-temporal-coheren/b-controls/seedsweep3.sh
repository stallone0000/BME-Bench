#!/bin/bash
# Round-3 seed-robustness sweep (private, NOT the hidden instance): rerun oracle
# with alternative phantom seeds. Usage: seedsweep3.sh BASESEED MULTSEED
set -eu
id=bme-139-miccai-distilling-temporal-coheren
root=/data/shared/benchmarks/bme-bench
base=$root/tasks/$id
here=$root/authoring/$id/b-controls
s1=$1; s2=$2
src=$here/r3/oracle/src
out=$here/r3-sweep/oracle-$s1-$s2; rm -rf "$out"; mkdir -p "$out"
t=$(mktemp -d); cp -p "$base/tests/"* "$t/"
sed -i "s/651780022/$s2/; s/90825118/$s1/" "$t/phantom.py"
docker run --rm --network none --cpus 2 --memory 4g -v "$t:/tests" -v "$src:/workspace/src" -v "$out:/logs/verifier" \
  bmebench-b-$id:verify bash /tests/test.sh >"$out/run.log" 2>&1 || true
docker run --rm -v "$(dirname $t):/p" bmebench-b-$id:verify rm -rf "/p/$(basename $t)"
python3 - "$out/results.json" <<'EOF'
import json,sys
lim=[.180,.031,.0230,.086,.214]; pool=[.036,.0195,.0179,.0365,.167]
r=json.load(open(sys.argv[1])); f=r['families']
print(sys.argv[1].split('/')[-2], r['counts'])
regs={k:v for k,v in f.items() if k!='pooled' and 'metrics' in v}
if regs:
    for i,a in enumerate(['motion','supervision','overlap','flicker','tail']):
        k=max(regs,key=lambda k:regs[k]['metrics'][i]); m=regs[k]['metrics'][i]
        p=f['pooled']['metrics'][i]
        print('  %-11s worst %-13s %.5f headroom %6.2f%% | pooled %.5f headroom %6.2f%%'%(a,k,m,100*(1-m/lim[i]),p,100*(1-p/pool[i])))
EOF
