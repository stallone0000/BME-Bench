from pathlib import Path
import hashlib, re
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
public = [t/'instruction.md',t/'task.toml',*sorted((t/'environment').rglob('*'))]
for p in t.rglob('*'):
    if p.is_dir():
        continue
    assert not p.is_symlink()
    text = p.read_text()
    forbidden = r'mrtrack|miccai|github|gitlab|zhang|qingpeng|long lei|yongxuan|shing.yan|cheng|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|arxiv|biorxiv|doi\b|mamba|2505[.]09450'
    assert not re.search(forbidden,text,re.I),p
with (a/'PUBLIC-HANDOFF.md').open('w') as f:
    print('''# Public handoff

SHA-256 covers every public file relative to the task root. The workspace is the Docker build context only. The verifier and solution are separate. Source review and scans found zero paper identifiers, target authors, repository links, venue, local account or host identifiers, shared paths or mirror addresses in the public files. The full task tree also passed the identifier scan. There are no archives. The Apache license and third-party scan copyright notice remain intact.

```text''',file=f)
    for p in public:
        if p.is_file():
            print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(t),sep='  ',file=f)
    print('```',file=f)
