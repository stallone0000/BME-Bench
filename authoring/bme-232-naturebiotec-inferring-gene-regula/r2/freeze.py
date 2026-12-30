from pathlib import Path
import json, secrets,shutil
r=Path(__file__).resolve().parent
t=r.parents[2]/'tasks'/r.parent.name
def values(name):
    data=json.loads((r/name/'results.json').read_text())
    return [c['details']['loss'] for c in data['cases'] if 'loss' in c['details']]
panels=['bounded','bounded-rep','bounded-third']
thresholds=[]
for i,x in enumerate(zip(*map(values,panels))):
    aim=(sum(x)/len(x))/(.805 if i<20 else .824)
    l=max(x)/.85
    h=min(x)/.76
    v=round(max(x[0]/.847,min(x[0]/.763,aim)),3)
    print(i,*x,'=>',v,[round(100*(1-y/v),2) for y in x])
    thresholds.append(v)
keys=['1','2','3','4','"pooled"']
limits='CONTRACT_LIMITS = {\n'
doc=''
for i,key in enumerate(keys):
    row=thresholds[i*5:i*5+5]
    limits+=f'    {key}: np.array({row}, dtype=np.float64),\n'
    doc+='| '+('Regime '+key if i<4 else 'Pooled')+' | '+' | '.join(f'{x:.3f}' for x in row)+' |\n'
f=t/'tests/verify_worker.py'
s=f.read_text()
s=s[:s.index('CONTRACT_LIMITS =')]+limits+'}\n\n'+s[s.index('N_STREAMS_PER_REGIME ='):]
s=s.replace('"loss": round(val, 6)','"loss": val')
f.write_text(s)
f=t/'environment/CONTRACT.md'
f.write_text(f.read_text().split('| Regime 1 |')[0]+doc)
out=r/'fresh-tests'
out.mkdir(exist_ok=False)
shutil.copy2(t/'tests/test.sh',out/'test.sh')
for x in [7232101,7232202,7232303,7232404]:
    n=secrets.randbits(32)
    print(x,n)
    s=s.replace(str(x),str(n))
(out/'verify_worker.py').write_text(s)
