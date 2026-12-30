from pathlib import Path
import hashlib, re, zipfile, json, math
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
public={str(p.relative_to(t)):digest(p) for p in (t/'environment').rglob('*') if p.is_file()}
for name in ['instruction.md','task.toml']: public[name]=digest(t/name)
assert public=={name:h for h,name in re.findall(r'^([a-f0-9]{64})  (.+)$',(a/'PUBLIC-HANDOFF.md').read_text(),re.M)}
deny=re.compile(rb'tonneau|labarbe|heuskin|lucas|radiopyo|github|gitlab|doi\b|arxiv|biorxiv|physics in medicine|decoding the chemistry|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|ae1fcc',re.I)
for f in t.rglob('*'):
 if not f.is_file():continue
 data=f.read_bytes()
 if f.suffix=='.npz':
  with zipfile.ZipFile(f) as z:
   assert all(i.date_time[0]==1980 and i.filename.endswith('.npy') for i in z.infolist())
   data+=b''.join(z.read(i) for i in z.namelist())
 assert not deny.search(data),f
for line in (a/'b-freeze.sha256').read_text().splitlines():
 h,path=line.split()
 p=a.parents[1]/path
 if p.name=='grade.py':p=a/'calibration/original-grade.py'
 assert digest(p)==h
for suite in ('fresh','pilot'):
 for f in (t/'tests').iterdir():
  g=a/'calibration'/suite/f.name
  if f.suffix=='.npz':assert digest(f)!=digest(g)
  elif f.name=='model.py':assert f.read_text().replace('813207','962451' if suite=='pilot' else '962463')==g.read_text()
  else: assert digest(f)==digest(g)
for f in (a/'a-controls/b_strong').iterdir():assert digest(f)==digest(a/'b-controls/strong'/f.name)
print('Public hashes, identifier audit, original freeze, stress generators, and B control verified.')
