from pathlib import Path
import json
r=Path(__file__).resolve().parent
t=r.parents[2]/'tasks'/r.parent.name
def loss(run):
    return [c['details']['loss'] for c in json.loads((r/run/'results.json').read_text())['cases'] if 'loss' in c['details']]
# Per-regime ceilings center the two development panels. The pooled
# ceiling imposes a tighter aggregate constraint on each readout.
vals=[]
for i,(x,y) in enumerate(zip(loss('calibrate'),loss('replicate'))):
    v=round((x+y)/2 / (.805 if i<20 else .825),3)
    vals.append(v)
    print(i,v,round(100-100*x/v,2),round(100-100*y/v,2))
keys=['1','2','3','4','"pooled"']
limits='CONTRACT_LIMITS = {\n'
doc=''
for i,key in enumerate(keys):
    row=vals[i*5:i*5+5]
    limits+=f'    {key}: np.array({row}, dtype=np.float64),\n'
    doc+='| '+('Regime '+key if i<4 else 'Pooled')+' | '+' | '.join(f'{x:.3f}' for x in row)+' |\n'
f=t/'tests/verify_worker.py'
s=f.read_text()
f.write_text(s[:s.index('CONTRACT_LIMITS =')]+limits+'}\n\n'+s[s.index('N_STREAMS_PER_REGIME ='):])
f=t/'environment/CONTRACT.md'
f.write_text(f.read_text().split('| Regime 1 |')[0]+doc)
