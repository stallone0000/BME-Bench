import hashlib,re,json
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
paths=sorted(p.relative_to(t) for p in t.rglob('*') if p.is_file())
hashes={}
for p in paths:
    assert not (t/p).is_symlink()
    blob=(t/p).read_bytes()
    s=blob.decode('utf-8')
    assert not re.search(r'shiqilong|hongyisen|zhousongtang|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|wasserstein|ismb|arxiv|github|gitlab|doi.org|w1ot|poseidonchan|2411\.00614|Yanshuo|Zhengmian|Heng Huang|Wei Chen',s,re.I),p
    if p.suffix=='.py':compile(s,str(p),'exec')
    hashes[str(p)] = hashlib.sha256(blob).hexdigest()
for p,digest in json.loads((t/'tests/pristine/hashes.json').read_text()).items():
    assert hashes["environment/"+p]==digest==hashes["tests/pristine/"+p]
public=[k for k in hashes if k.startswith('environment/') or '/' not in k]
assert len(public)==12
(a/'PUBLIC-HANDOFF.md').write_text('''# Round 2 public handoff

All public task files are listed below relative to the task root. The hashes cover the exact file bytes. Source review and a recursive scan found no publication or repository identifiers, personal or machine identifiers, private paths or mirror URLs. The generic license text is unchanged. There are no archives, symlinks, external downloads or public performance fixtures. The only example is a single interface check.

```text
'''+''.join(f'{hashes[p]}  {p}\n' for p in public)+'```\n')
(a/'logs-r2/task.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in hashes.items()))
print(len(hashes),'clean files,',len(public),'public')
