from pathlib import Path
import json,statistics,sys,re
r=Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
def metrics(seed):
    s=json.loads((r/seed/'results.json').read_text())['summary']
    return dict(s['regimes'],Pooled=s['pooled'])
data=list(map(metrics,sys.argv[1:]))
dev=data[0]
ceilings={}
for g,row in dev.items():
    ratio=.812 if g=='Pooled' else .806
    ceilings[g]={}
    for k,v in row.items():
        vals=[d[g][k] for d in data]
        avg=statistics.mean(vals)
        c=min(v/.763,max(v/.847,(.05*v+.95*avg)/ratio))
        ceilings[g][k]=float(f'{c:.5g}')
    print(g,ceilings[g])
    for i,d in enumerate(data):
        print(sys.argv[i+1],*(round(100*(1-d[g][k]/c),2) for k,c in ceilings[g].items()))
for k,c in ceilings['Pooled'].items():
    assert c < statistics.mean(row[k] for g,row in ceilings.items() if g!='Pooled')
if not (r/'publish').exists():sys.exit(0)
p=t/'tests/b_grader.py'
s=p.read_text()
p.write_text(s[:s.index('CEILINGS =')]+'CEILINGS = {\n'+''.join(f'    "{g}": {json.dumps(row)},\n' for g,row in ceilings.items())+'}\n\n'+s[s.index('# Eight acquisition'):])
p=t/'environment/CONTRACT.md'
s=p.read_text()
for g,row in ceilings.items():
    s=re.sub(r'(?m)^\| '+g+r' \|.*','| '+g+' | '+' | '.join(map(str,row.values()))+' |',s)
p.write_text(s)
