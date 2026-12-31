"""Replay both sets of limits on full precision trial logs. Reject missing gates."""
from pathlib import Path
import json,hashlib,ast,re,statistics,sys
here=Path(__file__).resolve().parent
task=here.parents[2]/'tasks'/here.parent.name
def manifest(path):
    return {k:h for h,k in map(str.split,path.read_text().splitlines())}
def sha(data):return hashlib.sha256(data).hexdigest()
frozen=manifest(here/'freeze.sha256')
for name,digest in frozen.items():
    assert sha((task/name).read_bytes())==digest,name
source=(task/'tests/bench.py').read_text()
limits=[ast.literal_eval(re.search('^'+key+'=(.*)',source,re.M)[1]) for key in ('POOL','WORST')]
dev=4186932
fresh=int((here/'held.seed').read_text())
controls=['r0_winner','strong_competent_baseline','shared_geometry','decoupled_or_static','standalone_bypass','nop']
def read(name):
    lines=(here/(name+'.log')).read_text().splitlines()
    assert lines[-1].startswith('reward ')
    assert lines[1].endswith('poly_utils.h')
    data=dict(estimate=lines[0].split()[0],transfer=lines[1].split()[0],
              reward=float(lines[-1].split()[1]),peak=int(lines[-2].split()[1])/2**20)
    if name in controls:
        assert data['reward']==0
    else:
        assert data['reward']==1
    if name in ['nop','standalone_bypass']:
        assert 'ValueError: transfer reproduction' in lines
        return data
    r,=[json.loads(l) for l in lines if l.startswith('{')]
    assert r['seed']==(fresh if name in ['freshA','freshB'] else dev)
    assert len(r['regimes'])==8 and len(r['metrics'])==6
    assert r['reward']==data['reward']
    # A strictly tighter pooled cap cannot rescue a failed submission.
    if r['limits']!=limits:
        assert r['limits'][0][2]==.00338 and limits[0][2]==.0033
        before=manifest(here/'cal/freeze.sha256')
        assert sha(source.replace('.00330,','.00338,').encode())==before['tests/bench.py']
        assert all(v==frozen[k] for k,v in before.items() if k not in ['tests/bench.py','environment/CONTRACT.md','task.toml'])
    peak=max(int(l.split()[-1]) for l in lines if 'iters ' in l)
    assert peak<=30
    pooled=[statistics.mean(a) for a in zip(*r['regimes'])]
    worst=[max(a) for a in zip(*r['regimes'])]
    assert max(abs(x-y) for x,y in zip(pooled,r['pooled']))<1e-14 and worst==r['worst']
    failed=[[m for m,x,cap in zip(r['metrics'],row,limits[1]) if x>cap] for row in r['regimes']]
    nfail=sum(bool(row) for row in failed)
    margins=[[100*(1-x/cap) for x,cap in zip(row,caps)] for row,caps in zip([r['pooled'],r['worst']],limits)]
    assert float(min(sum(margins,[]))>=0)==data['reward']
    if data['reward']:
        assert r['seconds']<=150
        assert min(sum(margins,[]))>=15 and max(sum(margins,[]))<=24,(name,margins)
    if name in ['r0_winner','strong_competent_baseline']:
        assert nfail>=4
    return dict(**data,pcg=peak,seconds=r['seconds'],seed=r['seed'],pooled=r['pooled'],worst=worst,
                failures=failed,failed_regimes=nfail,headroom=margins,sha256=r['output_sha256'])
if __name__=='__main__':
    names=sys.argv[1:] or ['dev1','dev2','freshA','freshB']+controls
    runs={n:read(n) for n in names}
    for n,v in runs.items():
        print(n,v['reward'],v.get('failed_regimes'),v.get('seconds'), [[round(x,2) for x in row] for row in v.get('headroom',[])])
    if len(sys.argv)==1:
        for first,other in [('dev1','dev2'),('freshA','freshB')]:
            for k in ['sha256','seed','estimate','transfer','pooled','worst']:
                assert runs[first][k]==runs[other][k]
        assert runs['dev1']['estimate']==runs['standalone_bypass']['estimate']
        assert runs['dev1']['sha256']!=runs['freshA']['sha256']
        for k,f in [('estimate','estimate.py'),('transfer','poly_utils.h')]:
            assert runs['r0_winner'][k]==sha((here.parent/'a-controls/r0_winner'/f).read_bytes())
        (here/'evidence.json').write_text(json.dumps(dict(limits=limits,runs=runs),indent=2)+'\n')
