"""Run in a test image with task root mounted at /task, alternate tests at /panel."""
import ast, re, sys, hashlib, collections
from pathlib import Path
import numpy as np
sys.path.insert(0,'/task/tests')
import sim, verify
root=Path('/task')
for f in list((root/'environment').glob('*'))+list((root/'tests').glob('*'))+[root/'instruction.md',root/'task.toml']:
    assert not re.search('https?://|github|miccai|sutureformer|arxiv|shiqilong|hongyisen|spark-7873|/data/shared|hf-mirror|modelscope|/home/',f.read_text(),re.I),f
    if f.suffix=='.py': ast.parse(f.read_text())
for k,v in {**verify.IMMUTABLE_SHA256,**verify.STARTER_EDITABLE_SHA256}.items():
    assert hashlib.sha256((root/'environment'/k).read_bytes()).hexdigest()==v
print('Public anonymity and file digests OK')
contract=(root/'environment'/'CONTRACT.md').read_text()
rows=[r.strip('| ').split(' | ') for r in contract.splitlines() if r.startswith('| ')][-5:]
for name,*cells in rows:
    region=name.lower().replace(' ','_')
    assert list(map(float,cells))==list(verify.CEILINGS[region].values())
for metric,ceiling in verify.CEILINGS['pooled'].items():
    assert ceiling<np.mean([verify.CEILINGS[r][metric] for r in sim.REGIME_NAMES])
print('All 30 limits identical. Each pooled ceiling is tighter than the average regime ceiling.')
master=int(Path('/panel/../fresh.seed').read_text())
for f in (root/'tests').iterdir():
    assert f.read_text().replace('714592031',str(master))==(Path('/panel')/f.name).read_text()
seen=set()
for seed in (714592031,master):
    items=sim.build_scored_schedule(seed)
    c=collections.Counter((x['regime'],x['cut_kf'],x['spacing']) for x in items)
    assert len(c)==16 and set(c.values())=={192}
    for item in items:
        assert item['seed'] not in seen
        seen.add(item['seed'])
print(len(seen),'unique movie seeds. Balance OK, only master seed changed.')
for length in (17,25):
    for r in sim.REGIME_NAMES:
        sweeps, enc, samples, pos=sim.wrist_panel(123456,r,length)
        start=5*(length//8)+1
        assert not pos[:start].any() and pos[start:].any()
        assert samples.shape==(length,10,4) and sweeps.shape==(24,length,10,4)
        assert enc.shape==(24,length,3)
        assert np.all(np.isfinite(enc))
print('Lock timing and dynamometer dimensions OK')
t=np.arange(9)
q=np.stack([t,np.zeros_like(t)],axis=1).astype(float)
p=np.zeros((8,9))
p[:,2]=1
for offset,landing,advance in ((0,0,0),(1,1,2),(-1,3,1)):
    z=verify.score_movie(q[0],q[1:]+[offset,0],p,q,1,2)
    assert z==dict(ade=abs(offset),landing=landing,advance=advance,velocity=abs(offset)/8,acceleration=abs(offset)/7,brier=0),z
assert np.isclose(verify.score_movie(q[0],q[1:],p*0+1/9,q,1,2)['brier'],8/9)
print('Exact track, one-pixel lead and shortfall, uniform probability checks OK')
