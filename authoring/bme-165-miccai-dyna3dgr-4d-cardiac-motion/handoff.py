from pathlib import Path
from hashlib import sha256
import re, tomllib, json
here=Path(__file__).resolve().parent
task=here.parents[1]/'tasks'/here.name
files=sorted(p for p in task.rglob('*') if p.is_file())
pub=[]
for p in files:
    assert not p.is_symlink()
    raw=p.read_bytes()
    s=raw.decode()
    m=re.search(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|https?://|github|gitlab|arxiv|miccai|dyna3d|windrise|xueming|\bdoi\b|bioRxiv|Pei Wu|Yingtai|Xin Luo|Zihang|Junhao|Jian Lu|Teng|Kevin Zhou|2507\.16608|0f3b9a515|\.tar\.gz',s,re.I)
    assert not m,(p,m)
    if p.suffix=='.py':compile(s,str(p),'exec')
    rel=p.relative_to(task)
    if rel.parts[0] in ('environment','task.toml','instruction.md'):
        pub.append(sha256(raw).hexdigest()+'  '+str(rel))
assert (task/'environment/LICENSE').read_bytes()==(here/'upstream-repo/licenses/3DGR-CAR-MIT.txt').read_bytes()
cfg=tomllib.loads((task/'task.toml').read_text())
assert cfg['environment']['gpus']==0 and 'environment' not in cfg['verifier']
assert not (task/'environment/docker-compose.yaml').exists()
text="""# Round 1 public handoff

Public SHA-256 inventory relative to task root, including the entire Docker build context. The scan covered all %d task files including private tests and solution. It found no paper identifiers, author names, venues, source URLs, host-specific paths, personal accounts, hostnames, internal groups or mirror strings. The component's corporate MIT notice remains byte-identical. All files are plain text. No archives, datasets, caches, compiled artifacts or source symlinks are in the task. CPU-only on the prescribed imaging base. One build/interface smoke only.

Use the current CONTRACT.md as the specification. The interface still accepts custom exported native symbols. The signal history, shape interpolation, covariance, density, path guard and both accuracy aggregations have changed. The two return arrays indexed by frame retain ED as their first entry. The clean reconstruction target uses equilibrium peaks. Every sequence must use the supplied compiled handle. The continuous gates apply to each pooled statistic and the highest regime statistic for each axis.

```text
%s
```
"""%(len(files),'\n'.join(pub))
(here/'PUBLIC-HANDOFF.md').write_text(text)
print(text)
