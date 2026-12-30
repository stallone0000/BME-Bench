from pathlib import Path
import hashlib, re, sys, tomllib

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
rx = re.compile(rb'github|gitlab|arxiv|biorxiv|\bmage\b|neurips|Neural Information Processing|generalizable multi|tuan|doan|simidjievski|nguyen|van-chien|van-tam|phan\b|quang|trung|duc-han|ngoc-son|doi:|stallone|zhousongtang|shiqilong|hongyisen|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|https?://',re.I)
for f in t.rglob('*'):
    assert not f.is_symlink(), f
    if not f.is_file():
        continue
    data=f.read_bytes()
    assert not rx.search(data) and not rx.search(str(f.relative_to(t)).encode()),f
    assert f.suffix not in {'.zip','.gz','.tar','.tgz','.pyc'}
    if f.suffix=='.py':
        compile(data,str(f),'exec')
paths=[t/'instruction.md',t/'task.toml']+sorted(p for p in (t/'environment').rglob('*') if p.is_file())
assert tomllib.loads(paths[1].read_text())['environment']['gpus']==0
p=a/'PUBLIC-HANDOFF.md'
p.write_text(p.read_text().split('```text')[0]+'```text\n'+''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(t)}\n' for f in paths)+'```\n')
print(len(paths),'public files, including all binary data. No prohibited strings detected.')
