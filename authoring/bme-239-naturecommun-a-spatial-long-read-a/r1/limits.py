"""Set fixed caps from two design suites only."""
from pathlib import Path
import json,sys
base=Path(__file__).resolve().parent
def scores(name):
    x=json.loads((base/name/'results.json').read_text())
    assert x['aggregates'] and len(x['regimes'])==6
    return {r['name']:r['metrics'] for r in x['regimes']}|{'pooled':x['aggregates']}
dev=scores(sys.argv[1])
cal=scores(sys.argv[2])
axes=('spatial','identity','family','phantom','lost_rep')
rows=[]
for regime, vals in dev.items():
    limits=[]
    for k in axes:
        a,b = vals[k],cal[regime][k]
        target=.798 if regime=='pooled' else .793
        cap=round(max(a/.843,min(a/.765, (.58*a+.42*b)/target)),5)
        limits.append(cap)
    rows.append('    '+repr(regime)+': dict(zip(AXES, '+repr(tuple(limits))+')),')
p=Path('tests/metrics.py')
s=p.read_text()
s=s[:s.index('LIMITS =')]+'LIMITS = {\n'+'\n'.join(rows)+'\n}\n\n\n'+s[s.index('def is_valid_umi'):]
p.write_text(s)
print(*rows,sep='\n')
