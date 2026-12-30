"""Audit gate outputs against frozen task contents before handoff."""
from pathlib import Path
import hashlib, json, math, re, sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
root=a/'runs/r1'
def read(k):
    return json.loads((root/(k+'.json')).read_text())
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def body(k):
    r=read(k)
    r.pop('peak_bytes')
    return r
assert body('reconstruction')==body('archived')
cfg=read('freeze')
assert cfg['files']=={str(f.relative_to(t)):sha(f) for f in sorted(t.rglob('*')) if f.is_file()}
for f in (t/'tests').iterdir():
    v=(a/'validation'/f.name).read_text()
    assert f.read_text().replace('SEED_OFFSET = 0','SEED_OFFSET = '+str(cfg['seed_offset']))==v
assert cfg['bank']==sha(a/'validation/bank.py')
names=['forecast','mortality','calibration','domain']
P,S=cfg['limits']['pool'],cfg['limits']['single']
grade=(t/'tests/grade.py').read_text()
doc=(t/'environment/CONTRACT.md').read_text()
assert 'pool = np.array('+repr(P)+')' in grade and 'single = np.array('+repr(S)+')' in grade
for name,x,y in zip(names,P,S):
    assert f'| {name.capitalize()} | {x} | {y} |' in doc
def measure(k):
    log=(root/(k+'.log')).read_text()
    m=re.search(r'real\s+(\d+)m([0-9.]+)s',log)
    secs=60*int(m[1])+float(m[2])
    r=read(k)
    assert len(r['cases'])==12 and len(r['families'])==6
    assert 'worker_failure' not in r
    assert r['peak_bytes']<3*1024**3
    assert 'reward '+str(r['reward']) in log
    assert r['counts']['pass']==sum(c['pass'] for c in r['cases'])
    result=dict(reward=r['reward'],seconds=secs,worker_peak=r['peak_bytes'],cgroup_peak=int(re.search('peak (\\d+)',log)[1]),counts=r['counts'])
    if k in ('standalone_bypass','nop'):
        assert all(c.get('error','').startswith('NotImplementedError') for c in r['cases'])
        assert k!='standalone_bypass' or 'Replay interface OK' in log
        assert r['reward']==0
        return result
    scores=[[c['errors'][n] for n in names] for c in r['cases']]
    for c,row in zip(r['cases'],scores):
        assert c['pass']==all(e<=s for e,s in zip(row,S))
    pool=[math.sqrt(sum(x*x for x in col)/12) for col in zip(*scores)]
    worst=list(map(max,zip(*scores)))
    for n,p in zip(names,pool):
        assert abs(r['pooled'][n]-p)<1e-12
    good=all(e<=s for e,s in zip(pool+worst,P+S))
    assert r['reward']==float(good)
    failed={c['family'] for c in r['cases'] if not c['pass']}
    result.update(pool=pool,single=worst,failed_families=sorted(failed),
                  failed_pooled=[n for n,e,s in zip(names,pool,P) if e>s],
                  failures_per_axis=[sum(x>s for x in col) for col,s in zip(zip(*scores),S)])
    if k.startswith('oracle'):
        assert good
        assert secs*4<=565
        margins=[100*(1-e/s) for e,s in zip(pool+worst,P+S)]
        result.update(headroom=margins,worker_factor=565/secs,overall_factor=600/secs)
        print(k,secs,'headroom',*[round(v,3) for v in margins])
        assert min(margins)>=15 and max(margins)<=24
    else:
        assert not good
        if k=='strong_competent_baseline':
            assert len(failed)>=4
    return result

if __name__=='__main__':
    results={}
    for k in ['oracle','oracle_repeat','oracle_val','oracle_val_repeat','r0_winner',
              'strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']:
        results[k]=measure(k)
        print(k,results[k]['reward'],results[k]['counts'])
    for k in ['oracle','oracle_val']:
        assert body(k)==body(k+'_repeat')
    (root/'audit.json').write_text(json.dumps(results,indent=2)+'\n')
