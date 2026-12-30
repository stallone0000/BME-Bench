import pathlib, hashlib, re, json, os, tomllib
a=pathlib.Path(__file__).resolve().parent.parent
t=a.parent.parent/'tasks'/a.name
s=json.loads((a/'seed_spec.json').read_text())
public=set((t/'environment').rglob('*'))|{t/'instruction.md',t/'task.toml'}
manifest=(a/'PUBLIC-HANDOFF.md').read_text()
hashed=set()
for h,f in re.findall('^([a-f0-9]{64})  (.+)$',manifest,re.M):
    assert hashlib.sha256((t/f).read_bytes()).hexdigest()==h
    hashed.add(t/f)
assert hashed==public
assert os.access(t/'solution/solve.sh',os.X_OK)
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
for f in t.rglob('*'):
    assert not f.is_symlink()
    if not f.is_file():continue
    content=f.read_text()
    assert not re.search(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|github|gitlab|arxiv|bioRxiv|doi\b|cvpr|Tell2Adapt|Yulong Shi|Shijie Li|Ziyi Li|Lin Qi|2603\.05012|\bVPR\b|\bCAPR\b|Visual Plausibility|derekshiii',content,re.I), f
assert len([f for f in t.rglob('*') if f.is_file()])==12
original=json.loads((a/'upstream-repo/assets/target_dist.json').read_text())
current=json.loads((t/'environment/cardiac.json').read_text())
for k in current:
    for n,v in current[k].items():
        assert v==original[k][n]
print('10 public checksums, task-wide text scan, executable bit, CPU configuration and prior subset OK')
