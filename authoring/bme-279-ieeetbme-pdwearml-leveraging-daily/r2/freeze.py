from pathlib import Path
import json, ast, statistics, hashlib
r=Path(__file__).resolve().parent
t=r.parents[2]/'tasks'/r.parent.name
p=t/'tests/verify.py'
def read(run):
    doc=json.loads((r/run/'results.json').read_text())
    return {c['name']:c['value'] for c in doc['cases'] if 'windows' in c}
a,b=read('cal'),read('cal2')
assert len(a)==len(b)==30
keys=[name[:-2] for name in a if name.endswith('_E')]
keys=keys[-1:]+keys[:-1]
table={}
contract=t/'environment/CONTRACT.md'
lines=contract.read_text().splitlines()
idx=next(i for i,x in enumerate(lines) if x.startswith('| Evaluation set'))
lines[idx]='| Evaluation set | E | Q | A | C | P | D |'
lines[idx+1]='| --- |'+' ---: |'*6
for i,key in enumerate(keys):
    table[key]={}
    for metric in 'EQACPD':
        name=key+'_'+metric
        x,y=a[name],b[name]
        target=statistics.mean((x,y))/.805
        ceiling=round(target,5 if metric!='Q' else 4)
        table[key][metric]=ceiling
        print(name, x,y,ceiling, *(round(100*(1-z/ceiling),3) for z in [x,y]))
    lines[idx+i+2]='| '+lines[idx+i+2].split('|')[1].strip()+' | '+' | '.join(str(z) for z in table[key].values())+' |'
contract.write_text('\n'.join(lines)+'\n')
s=p.read_text()
s=s[:s.index('LIMITS =')]+ 'LIMITS = {\n'+''.join('    '+json.dumps(k)+': '+json.dumps(v)+',\n' for k,v in table.items())+'}\n\n'+s[s.index('MAX_NORM ='):]
p.write_text(s.replace('thr:.4f','thr:.5f'))
print('30 thresholds frozen from two development draws')
