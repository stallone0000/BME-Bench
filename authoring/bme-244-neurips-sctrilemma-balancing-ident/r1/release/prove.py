"""Check the private trial records against the shipped files and public limits."""
from check import here, matrix, axes
import sys, json, hashlib, statistics, re, subprocess
a=here.parents[1]
root=a.parents[1]
t=root/'tasks'/a.name
arch=root/'easy-pool'/(a.name+'__round-0')
def sha(buf):
    return hashlib.sha256(buf).hexdigest()
def load(path):
    j=json.loads((path/'results.json').read_text())
    assert float((path/'reward.txt').read_text())==j['reward']
    return j
def replay():
    source=a/'a-controls/r0_winner'
    subprocess.run([sys.executable,source/'check_replay.py'],check=True)
    old_path=here.parent/'r0_winner-archived'
    previous=load(old_path)
    original,=(root/'synth/harbor-jobs/bme-sol-bme-244-neurips-sctrilem-r0-a1-1798643109').glob('*/verifier/results.json')
    job=json.loads(original.read_text())
    assert previous['reward']==job['reward']==1
    assert matrix(previous)==matrix(job)
    for f in [source/'vae.py',arch/'tests/run_eval.py']:
        assert sha(f.read_bytes()) in (old_path/'run.log').read_text()
    for f in (t/'environment/panel').glob('*'):
        assert f.read_bytes()==(arch/'environment/panel'/f.name).read_bytes()
    print('R0 archived scores match original 12 regimes and pool')
def expected(name):
    base=(t/'environment/panel/vae.py').read_bytes()
    if name=='nop': return base
    if name=='r0_winner': return (a/'a-controls/r0_winner/vae.py').read_bytes()
    if name=='oracle':
        body=(t/'solution/solve.sh').read_bytes().split(b"<<'PY'\n")[1].rsplit(b'\nPY',1)[0]
        return base.split(b'        """Return (denoised fractions')[0]+body+b'\n'
    return base.split(b'        raise NotImplementedError')[0]+(a/'a-controls'/f'{name}.py').read_bytes()

def trial(name,tag='final',seed=None):
    folder=here/f'{name}-{tag}'
    data=load(folder)
    log=(folder/'run.log').read_text()
    code=(t/'tests/run_eval.py').read_bytes()
    if seed is not None:
        code=re.sub(rb'(?m)^SEED = [0-9]+',f'SEED = {seed}'.encode(),code)
    for src in [expected(name),code,(t/'tests/test.sh').read_bytes(),(t/'environment/CONTRACT.md').read_bytes()]:
        assert sha(src) in log,(folder,sha(src))
    assert data['reward']==float(name=='oracle')
    if name=='nop':
        assert 'NotImplementedError' in data['cases'][-1]['detail']
        print('nop rejected at entry point')
        return
    assert 'Interface OK' in log
    cases={case['name']:case for case in data['cases']}
    assert len(cases)==15 and all(c['passed'] for k,c in cases.items() if not k.startswith(('pooled_','R')))
    scores=matrix(data)
    assert list(scores)==['R01','R02','R03','R04','pooled']
    doc=(t/'environment/CONTRACT.md').read_text()
    head={}
    for k,row in scores.items():
        if k=='pooled':
            rows=list(data['regimes'].values())
        else:
            rows=cases[k+'_ceiling_sla']['metrics']['per_seed']
            assert len(rows)==6
        head[k]={}
        for m in axes:
            assert abs(row[m]-statistics.mean(r[m] for r in rows))<1.e-12
            limits=[float(x.strip()) for x in re.search(r'^\| '+m+r' \| (.+) \|$',doc,re.M)[1].split('|')]
            idx=['pooled','R01','R02','R03','R04'].index(k)
            limit=limits[idx]
            assert limit==data['ceilings'][k][m]
            head[k][m]=100*(1-row[m]/limit)
    failed={k:[m for m,v in h.items() if v<0] for k,h in head.items()}
    if name=='oracle':
        wall=int(re.search(r'wall_ms (\d+)',log)[1])/1000
        assert wall<=140 and data['resource_usage']['elapsed_sec']<=140
        for k,h in head.items():
            print(tag,k,*['%.3f'%h[m] for m in axes])
        for m in axes:
            vals=[head[k][m] for k in data['regimes']]
            assert 15<=min(vals)<=24 and max(vals)<=28 and 15<=head['pooled'][m]<=24
        print('wall',wall,'ratio',560/wall)
    else:
        print(name,failed)
        assert failed['pooled'] and all(failed.values())
    return data,head
