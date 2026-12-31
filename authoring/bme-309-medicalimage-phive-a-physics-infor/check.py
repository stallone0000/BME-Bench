from pathlib import Path
import hashlib,re,json,sys,tomllib,ast
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
public=[t/'task.toml',t/'instruction.md',*sorted((t/'environment').rglob('*'))]
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
for f in t.rglob('*'):
    assert not f.is_symlink()
    if f.is_dir():continue
    s=f.read_text()
    if f.suffix=='.py':ast.parse(s)
    pattern=r'phive|shamaei|niess|hingerl|strasser|osburg|eckstein|bogner|motyka|medical image analysis|medrxiv|arxiv|biorxiv|doi\b|10\.1016|10\.1101|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|modelscope|https?://|physics.informed variational|636d95e'
    assert not re.search(pattern,s,re.I),(f,re.search(pattern,s,re.I))
assert (t/'environment/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
header="""# Public handoff

All public files are listed below, relative to the task directory. SHA-256 covers exact file bytes. No public links, archives, private fixtures or extra artifacts. A full-tree text scan and public-file review found zero paper identity, authorship, venue, publication or repository identifiers, host identifiers, user names, shared paths or mirror URLs. The MIT notice retains its original anonymous placeholder.

```text
"""
(a/'PUBLIC-HANDOFF.md').write_text(header+''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}\n' for p in public if p.is_file())+'```\n')
print('checked',len(public),'public files')
