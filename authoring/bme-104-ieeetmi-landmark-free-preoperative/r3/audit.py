import json, sys, hashlib, re
from pathlib import Path
import numpy as np
root=Path('/task')
r=Path('/run-data')
public=sorted([*root.joinpath('environment').rglob('*'),root/'instruction.md',root/'task.toml'])
deny=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|doi\.org|self.p2ir|lepard|IEEE|TMI|2504\.15152|11016089|Jun Zhou|Bingchen Gao|Kai Wang|Jialun Pei|Pheng-Ann Heng|Jing Qin|Landmark.Free Preoperative'
for p in root.rglob('*'):
 assert not p.is_symlink()
 if p.is_file():
  assert not re.search(deny,p.read_text(),re.I),p
for name in ['engine.py','models/__init__.py','models/operators.py']:
 assert (root/'environment'/name).read_bytes()==(root/'tests'/name).read_bytes()
print('Fixed files and anonymity OK')
def read(name): return json.loads((r/(name+'.json')).read_text())
s=(root/'environment/CONTRACT.md').read_text().split('| Initial placement (mm)')[1]
limits=np.array([[float(v) for v in line.split('|')[-4:-1]] for line in s.splitlines()[:6]]).T
for mode in sys.argv[1:]:
 d=read(mode)
 assert d['peak_bytes']<3*2**30
 if 'frames' not in d:
  assert mode in ['nop','standalone_bypass'] and d['counts']['pass']==0
  print(mode,d['failure'])
  continue
 a=np.array(d['frames'])
 assert a.shape==(20,6,6) and np.isfinite(a).all()
 vals=np.vstack([a.mean(1),a.reshape(10,12,6).mean(1),a.mean((0,1))])
 for j,c in enumerate(d['cases']):
  bound=limits[2 if j<20 else 1 if j<30 else 0]
  assert np.array_equal(c['limits'],bound)
  assert np.allclose(c['values'],vals[j],rtol=0,atol=1e-14)
  assert c['passed']==bool(np.all(vals[j]<=bound))
 misses=vals[20:30]>limits[1]
 print(mode,d['counts'],misses.sum(0),'multi',np.sum(misses.sum(1)>=2))
 if mode in ['dev','repeat','unseen','unseen2']:
  assert d['counts']['pass']==31
  slack=1-np.stack((vals[-1],vals[20:30].max(0),vals[:20].max(0)))/limits
  print(slack.min(),slack.max())
  assert slack.min()>=.15 and slack.max()<=.24
 else:
  assert np.sum(misses.sum(1)>=2)>=4
for x,y in [('dev','repeat'),('unseen','unseen2')]:
 assert read(x)['frames']==read(y)['frames']
 print(x,y,'identical')
