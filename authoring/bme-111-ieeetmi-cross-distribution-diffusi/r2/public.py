"""Regenerate the public manifest only from the final task tree."""
from pathlib import Path
import hashlib
author = Path(__file__).resolve().parents[1]
root = author.parents[1]/'tasks'/author.name
terms = ('gitlab','biorxiv','cross distribution','Shuo Han','Haiyang Mao','Yu Shi','Changsheng Fang','Jianjia Zhang','Weiwen Wu','Hengyong Yu','transactions on medical imaging','shiqilong','hongyisen','stallone','pypi.tuna','mirrors.tuna','tsinghua.edu','hf-mirror','aliyun','fdb1e51f4750281112ca4e833fde4c2a5f1c122b','doi.org','http://','https://','github','arxiv','CDPIR','cross-distribution','ieee','TMI.2026','graeme','haodong','zhousongtang','/home/','/data/shared','labdata','spark-7873','mirror','prefetched','authoring/','11494143','3687173','2509.13576')
public = []
for f in sorted(root.rglob('*')):
    assert not f.is_symlink() and '__pycache__' not in f.parts
    if f.is_dir(): continue
    data = f.read_bytes()
    for term in terms:
        assert term.lower().encode() not in data.lower(), (f,term)
    rel = f.relative_to(root)
    if rel.parts[0] not in ['tests','solution']:
        public.append(f'{hashlib.sha256(data).hexdigest()}  {rel}')
assert len(public)==13
(author/'PUBLIC-HANDOFF.md').write_text('''# Round 2 public handoff

The task has one offline CPU reconstruction engine with two editable modules. The controller commits a baseline before the contrast acquisition and owns the prior and detector history. The acquisition contract defines the pulse equations, data fields, stage protocol, limits and all five errors. Public smoke checks one reduced stage for shapes and finiteness.

The build context contains only the public environment. Source files and the flat numeric weight vector were checked for source attribution, links, private identities, paths and mirror strings. The scan found no source attribution or private identifiers. The following SHA-256 digests are relative to the task root.

```text
'''+'\n'.join(public)+'\n```\n')
print('13 public files verified')
