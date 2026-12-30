from pathlib import Path
import json
import hashlib

a=Path(__file__).resolve().parent
e=a/'r1'
t=a.parents[1]/'tasks'/a.name
tests = ['dev1','dev2','fresh1','fresh2','r0_winner','adaptive_r0','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
def get(k):
    return json.loads((e/(k+'.json')).read_text())
def margins(d):
    return [100*(1-x/y) for r in d['summary'].values() for x,y in zip(r['means'],r['limits'])]
if __name__=='__main__':
    for line in (e/'freeze.sha256').read_text().splitlines():
        h,file=line.split()
        assert hashlib.sha256((t/file).read_bytes()).hexdigest()==h,file
    for k in tests:
        f=e/(k+'.json')
        if not f.exists() or not f.stat().st_size: continue
        d=get(k)
        m=margins(d)
        print(k,d['counts'],d['reward'],round(d['wall_s'],2),round(d['seconds'],2),[round(v,3) for v in [min(m),max(m)]] if m else None)
        print([c['id'] for c in d['cases'] if not c['passed']])
        if k in tests[:4]:
            print([(i,round(v,2)) for i,v in enumerate(m) if not 15<=v<=24])
