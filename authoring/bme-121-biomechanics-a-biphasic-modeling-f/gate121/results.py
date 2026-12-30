import json
from pathlib import Path
root=Path(__file__).resolve().parent
def read(d):
    return json.loads((d/'verifier/results.json').read_text())
def summary(d):
    rows=d['cases'][1:13]
    return [[r['scores'][k] for k in d['cases'][-1]['scores'].keys()] for r in rows]
def axes(d):
    v=summary(d)
    return [list(d['cases'][-1]['scores'].values()),list(map(max,zip(*v)))]
limits=[[.45,.389,.392,1.01,1.26,1.23],[.627,.592,.598,1.24,1.28,1.51]]
if __name__=='__main__':
    for path in sorted(root.glob('**/verifier/results.json')):
        d=read(path.parent.parent)
        if 'seconds' not in d:continue
        print(path.parent.parent.name,d['counts'],round(d['seconds'],2),round(d['peak_nonfile_bytes']/2**20,1))
        if d['counts']['pass']==14:
            for v,b in zip(axes(d),limits):
                print([round(x,6) for x in v],[round(100*(1-x/t),2) for x,t in zip(v,b)])
        else: print([(r['id'],len(r.get('failed',[]))) for r in d['cases'] if not r['pass']])
