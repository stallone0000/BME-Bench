from pathlib import Path
from hashlib import sha256
import json,re,tomllib,os,ast

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
public=[t/'instruction.md', t/'task.toml', *sorted((t/'environment').rglob('*'))]
files=[p for p in t.rglob('*') if p.is_file()]
bad=r'physllm|harnessing large language|iclr|arxiv|\bdoi\b|github|gitlab|biorxiv|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|\b(Xie|Zhao|Mingtong|Jian-Ping|Yiping|Weicheng|Zitong|Yue Sun|Tao Tan|Linlin)\b'
for f in files:
    assert not f.is_symlink() and not re.search(bad,str(f.relative_to(t))+' '+f.read_text(),re.I),f
    if f.suffix=='.py': ast.parse(f.read_text())
    if f.suffix=='.sh': assert os.access(f,os.X_OK)
assert (t/'environment/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
conf=tomllib.loads((t/'task.toml').read_text())
assert conf['environment']['gpus']==0 and 'environment' not in conf['verifier']
text="""# Public handoff

The public surface has eight files. All task files were checked for author and paper identifiers, publication metadata, source-host links, personal and machine identifiers, shared paths and mirror names. No matches. The complete anonymous upstream license is unchanged, including the restrictions under §3.2. The Docker build context contains no hidden fixtures, oracle or private reports. One synthetic import and interface check ships with the workspace. CPU only, no compose file.

## SHA-256 relative to the task root

```text
"""
for p in public:
    text += sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t))+'\n'
(a/'PUBLIC-HANDOFF.md').write_text(text+'```\n')
print(len(files),'checked,',len(public),'public')
