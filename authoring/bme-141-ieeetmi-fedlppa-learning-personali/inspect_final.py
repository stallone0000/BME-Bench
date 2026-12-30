from pathlib import Path
import re, json
here = Path(__file__).resolve().parent
logs = here/'verified'
seed = json.loads((here/'seed_spec.json').read_text())
t = here.parents[1]/'tasks'/here.name
checks = (t/'tests/check.py').read_text()
def limits(name):
    return list(map(float,re.search(name+r' = np.array\(\[(.*?)\]',checks)[1].split(',')))
pool, worst = limits('POOL'),limits('WORST')
names=['disc','cup','tail','rim','move']
def values(xs):return list(map(float,xs))
def read(name):
    lines = (logs/name).read_text().splitlines()
    rows = [r.split() for r in lines if r.startswith('regime')]
    assert len(rows)==12
    stats=[values(r[2:7]) for r in rows]
    max_scores=list(map(max,zip(*stats)))
    pooled = next(r.split() for r in lines if r.startswith('pooled'))
    bad = [[n for n,v,c in zip(names,row,worst) if v>c] for row in stats]
    return dict(rows=rows, pooled=values(pooled[1:6]), worst=max_scores, kkt=float(pooled[-1]),
        reward=lines[-1], time=float(lines[-3].split()[1]), peak=int(lines[-2].split()[1]),
        bad=bad, unsafe=sum(r[-1]!='True' for r in rows))
def margin(v,c):return 100*(1-v/c)
if __name__=='__main__':
    for f in sorted(logs.glob('*')):
        if f.name=='build':continue
        try:r=read(f.name)
        except Exception: continue
        print(f.name,r['reward'],r['time'],r['peak'],r['kkt'],r['unsafe'])
        for k,lim in [('pooled',pool),('worst',worst)]:
            print(k,r[k],[round(margin(v,c),2) for v,c in zip(r[k],lim)])
        if r['reward']=='0.0': print({i:m for i,m in enumerate(r['bad']) if len(m)>=2})
