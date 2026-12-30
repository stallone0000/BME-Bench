from pathlib import Path
import json,re,hashlib
d=Path(__file__).resolve().parent
a=d.parent
t=a.parents[1]/'tasks'/a.name
for s in (d/'frozen.sha256').read_text().splitlines():
    h,f=s.split()
    assert hashlib.sha256((t/f).read_bytes()).hexdigest()==h
assert (d/'fresh/workloads.py').read_text().replace('1605589009','1837219')==(t/'tests/workloads.py').read_text()
for p in (t/'tests').iterdir():
    if p.name!='workloads.py': assert (d/'fresh'/p.name).read_bytes()==p.read_bytes()
runs='dev1 dev2 fresh1 fresh2'.split()
required='r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop'.split()
controls=required+['independent_routing']
metrics='expression phase activity capture state'.split()
def load(name):
    s=(d/'logs'/(name+'.log')).read_text()
    result=json.loads(s[s.index('{'):])
    wall,peak=map(int,re.search(r'wall (\d+) peak (\d+)',s).groups())
    result.update(wall=wall,peak=peak/2**20)
    result['regimes']=[c for c in result['cases'] if 'ratios' in c]
    result['bad']=sum(not c['passed'] for c in result['regimes'])
    if name in runs:
        assert result['reward']==1 and result['counts']['pass']==20 and len(result['regimes'])==6
        assert 4*wall<=600 and 4*result['meta']['worker_wall_sec']<=400
        for vals,bound in [(result['meta']['pooled_ratios'],1.24)]+[(c['ratios'],1.30) for c in result['regimes']]:
            assert all(.15<=1-vals[key]/bound<=.24 for key in metrics)
    if name in required:
        assert result['reward']==0
    if name in required[:2]:
        assert result['bad']>=4 and all(c['ratios'] for c in result['regimes'])
        assert result['families']['resource_budget']['pass']==2
    return result
if __name__=='__main__':
    for n in runs+controls:
        f=d/'logs'/(n+'.log')
        if not f.exists() or f.stat().st_size<500: continue
        data=load(n)
        print(n,data['reward'],data['bad'],data['wall'],data['meta'].get('pooled_ratios'))
