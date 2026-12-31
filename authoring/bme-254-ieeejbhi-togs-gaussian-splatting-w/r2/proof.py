from pathlib import Path
import json,re,hashlib
d=Path(__file__).resolve().parent
a=d.parent
t=a.parents[1]/'tasks'/a.name
before,after=[dict((f,h) for h,f in re.findall(r'^([a-f0-9]{64})  (.*)$',(d/f'{name}.sha256').read_text(),re.M)) for name in ('balanced','frozen')]
assert {k for k in before if before[k]!=after[k]}=={'./environment/CONTRACT.md','./tests/run_verifier.py'}
s=(t/'tests/run_verifier.py').read_text()
x=json.loads((d/'logs/balanced.json').read_text())['metrics']
idx=list(x)
initial={k:{m:v['ceiling'] for m,v in x[k].items()} for k in idx[-1:]+idx[:-1]}
s=s[:s.index('CEILINGS =')]+'CEILINGS = {\n'+''.join('    '+repr(k)+': '+repr(row)+',\n' for k,row in initial.items())+'}\n\n'+s[s.index('STUDIES_PER_REGIME ='):]
assert hashlib.sha256(s.encode()).hexdigest()==before['./tests/run_verifier.py']
seeds=[]
for shift in [0,int((d/'fresh-seed').read_text())]:
    seeds.extend(shift+base+offset+1000*r for base in (4268401,78336333276927,78730472668539) for r in range(4) for offset in range(16))
assert len(set(seeds))==384
for f,g in [('balanced','dev'),('fresh','validation')]:
    r0,r1=[json.loads((d/'logs'/f'{n}.json').read_text()) for n in (f,g)]
    assert r0['all_passed'] and r1['all_passed']
    changes=0
    for k,row in r0['metrics'].items():
        for m,entry in row.items():
            new=r1['metrics'][k][m]
            assert new['value']==entry['value'] and new['ceiling']<=entry['ceiling']
            changes+=int(new['ceiling']<entry['ceiling'])
    assert changes==11
    print(g,'30 identical unrounded values, 11 tightenings, 0 relaxations.',next(q['detail'] for q in r1['cases'] if q['name']=='repeat_determinism'))
print('Both full cohorts passed before and after tightening. All 384 seeds distinct. Original grader hash verified by reversing only the ceiling table.')
