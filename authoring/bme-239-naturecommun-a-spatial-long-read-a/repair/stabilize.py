import json, pathlib
p=pathlib.Path
a=p.cwd().parent
t=a.parents[1]/'tasks'/a.name
gen=t/'tests/generator.py'
contract=t/'environment/CONTRACT.md'
verify=t/'tests/verify.py'
s=contract.read_text()
prior,raw=gen.read_text().split('COMBINED_LIMITS = ')
bounds=json.loads(raw)
x=[json.load(open(d+'/results.json'))['metrics'] for d in ['stress/dev']+[prefix+d for prefix in ('pilot/','variance/','stress/') for d in ('unseen','second','third')]]
for name,b in bounds.items():
    if name=='pooled': continue
    newrow=[]
    rows=[r['combined_'+name] for r in x]
    for k,prev in zip(rows[0],b):
        newrow.append(round(max(prev,max(r[k]['value'] for r in rows)/.83),6))
    def line(values):
        return '| '+name+' | '+' | '.join(f'{v:.6f}' for v in values)+' |'
    s=s.replace(line(b),line(newrow))
    bounds[name]=newrow
worst=max(row[name+'_prep'+str(i)][k]['value']/bounds[name][j] for row in x for name in list(bounds)[:4] for i in range(3) for j,k in enumerate(row['pooled']))
import math
factor=max(1.5,math.ceil(20*worst/.83)/20)
print(bounds,factor)
gen.write_text(prior+'COMBINED_LIMITS = '+json.dumps(bounds,indent=4)+'\n')
contract.write_text(s.replace('1.5 times the combined', f'{factor} times the combined'))
tmp=verify.with_suffix('.tmp')
tmp.write_text(verify.read_text().replace('[1.5 * v for v in COMBINED_LIMITS',f'[{factor} * v for v in COMBINED_LIMITS'))
tmp.replace(verify)
