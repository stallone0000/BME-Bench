from pathlib import Path
import ast,json
here=Path(__file__).resolve().parent
task=here.parents[2]/'tasks'/here.parent.name
limits=ast.literal_eval((task/'tests/scans.py').read_text().split('limits = np.array(')[1].split(')')[0])
def load(name):
    return json.loads((here/name/'results.json').read_text())
def summary(d):
    x=[list(c['metrics'].values()) for c in d['cases'] if 'metrics' in c]
    assert len(x)==25
    return [x[-1]]+[[max(col) for col in zip(*x[i:i+6])] for i in range(0,24,6)]
def margins(x):
    return [[100*(1-v/u) for u,v in zip(l,row)] for l,row in zip(limits,x)]
def failures(d):
    scores=[list(c['metrics'].values()) for c in d['cases'] if 'metrics' in c]
    bad=[[x>y for x,y in zip(row,limits[i//6+1])] for i,row in enumerate(scores[:24])]
    return [sum(col) for col in zip(*bad)], [sum(any(row) for row in bad[i:i+6]) for i in range(0,24,6)], [i for i,row in enumerate(bad) if sum(row)>=2]
if __name__=='__main__':
    for p in sorted(here.glob('*/results.json')):
        d=load(p.parent.name)
        print(p.parent.name,d['counts']['pass'],round(sum(c.get('seconds',0) for c in d['cases']),1),failures(d))
        if d['counts']['pass']==27 and not p.parent.name.startswith('pilot'):
            for row in margins(summary(d)): print(' '.join('%5.2f'%v for v in row))
