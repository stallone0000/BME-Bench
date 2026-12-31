"""Fail closed on control rewards, per-case failures, time and score margins."""
import json
from pathlib import Path
import re
import sys

base = Path(__file__).resolve().parent
a = base.parent
task = a.parents[1] / 'tasks' / a.name
contract = (task / 'environment/CONTRACT.md').read_text()
pairs = re.findall(r'^\| [^|]+ \| ([0-9.]+) \| ([0-9.]+) \|$',contract,re.M)
assert len(pairs)==5
pool,local=zip(*[(float(p),float(l)) for p,l in pairs])
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
seeds = [613859, *map(int,(base/'seeds').read_text().split())]
runs=['dev1','dev2','fresh1','fresh2','unseen1','unseen2']
def get(name):
    root=base/name if name=='replay_old' else base/'final'/name
    d=json.loads((root/'results.json').read_text())
    assert d['counts']['total']==len(d['cases'])
    d['reward']=float((root/'reward.txt').read_text())
    d['peak_mib']=int((root/'peak').read_text())/2**20
    return d
def regimes(d):
    return list(d['families'].items())[2:-1]
def pct(values,limit):
    return [100*(1-x/y) for x,y in zip(values,limit,strict=True)]
def check_run(name):
    d=get(name)
    assert d['reward']==1 and d['counts']==dict(total=320,**{'pass':320,'fail':0})
    f=d['families']['pooled_sla_and_resources']
    assert list(f['pooled_limits'].values())==list(pool)
    assert f['metrics']['wall_sec'] <= 570/4
    assert d['peak_mib'] < 3072
    margins={reg:pct(v['means'].values(),local) for reg,v in regimes(d)}
    margins['pooled']=pct(f['pooled'].values(),pool)
    flat=[x for row in margins.values() for x in row]
    print(name,round(min(flat),3),round(max(flat),3),f['metrics'],d['output_sha256'])
    assert len(flat)==35 and min(flat)>=15 and max(flat)<=24, margins
    return margins
def check_control(name):
    d=get(name)
    assert d['reward']==0 and d['counts']['total']==320
    assert all(c['status']=='pass' for c in d['cases'] if c['id'].startswith('budget_'))
    if name in controls[:3]:
        assert all(c['status']=='pass' for c in d['cases'] if 'sla_' not in c['id'])
        assert sum(bool(v['fail']) for _,v in regimes(d))>=4
    print(name,d['counts'])
if __name__=='__main__':
    if sys.argv[1:]:
        for n in sys.argv[1:]:
            (check_control if n in controls else check_run)(n)
    else:
        for name in controls: check_control(name)
        margins={name:check_run(name) for name in runs}
        for x,y in zip(runs[::2],runs[1::2]):
            assert margins[x]==margins[y] and get(x)['output_sha256']==get(y)['output_sha256']
        assert len({get(n)['output_sha256'] for n in runs})==len(seeds)
        assert get('replay_old')['reward']==1
        (base/'margins.json').write_text(json.dumps(margins,indent=2)+'\n')
