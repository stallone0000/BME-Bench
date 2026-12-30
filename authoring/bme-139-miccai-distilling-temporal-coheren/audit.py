import ast,hashlib,re,subprocess,tomllib
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
public=[]
banned=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|MICCAI|arxiv|biorxiv|doi\b|dydevelop|dtc.trus|trus-v|github|gitlab|https?://|Dong Yeong|JunGyu|Jaewon|June Young|Myeongseop|Jinwook|Taek Min|Young-Gon|Distilling Temporal|Dual.scale Prototype Alignment|Confidence.Weighted Temporal Consistency|Temporally Consistent Learning|Seoul National|Yonsei|2606\.31198|70c2a742'
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if p.is_dir(): continue
    rel=p.relative_to(t)
    assert not re.search(banned,str(rel)+'\n'+p.read_text(),re.I),p
    if p.suffix=='.py': ast.parse(p.read_text())
    if p.suffix=='.sh': subprocess.run(['bash','-n',str(p)],check=True)
    if p.suffix=='.toml': tomllib.loads(p.read_text())
    if rel.parts[0] in ['environment','instruction.md','task.toml']:
        public.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(rel))
assert len(public)==13
(a/'PUBLIC-HANDOFF.md').write_text('''# Public file handoff

The manifest covers the complete environment, instruction and task definition. Paths are relative to the task directory. All files are plain text. The visible tree contains no paper title, authors, venue, identifier, upstream link, internal identity, host path or mirror. The same scan covered all private task files. There are no archives, symlinks, datasets or checkpoints in the task.

The ARM64 image runs offline on CPU. The visible fixture is one shape check. No test or solution file enters the build context.

## SHA-256

```text
'''+'\n'.join(public)+'\n```\n')
print('PASS',len(public))
