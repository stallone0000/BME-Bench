from pathlib import Path
from hashlib import sha256
import os,re,ast
a=Path(os.environ['a'])
t=Path(os.environ['t'])
r=a/'upstream-repo/codes/src'
for name in ('graph_model.py','embeddings.py'):
    def trees(path):
        return {f.name:ast.dump(f) for f in ast.parse(path.read_text()).body if hasattr(f,'name')}
    before,after=trees(r/name),trees(t/'environment'/name)
    for k in set(before)&set(after):
        assert before[k]==after[k]
        print('identical AST',k)
pattern = r"medrep|jamia|arxiv|biorxiv|Kim\b|Junmo|Kwangsoo|Jiwon|Namkyeong|\bLee\b|\bdoi\b|github|gitlab|2504\.08329|ocag032|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|GRACE|medtok|http[s]?://"
for f in t.rglob('*'):
    assert not f.is_symlink()
    if f.is_file():
        text = f.read_text()
        assert not re.search(pattern,str(f.relative_to(t))+' '+text,re.I), f
print('Anonymity check passed')
with (a/'PUBLIC-HANDOFF.md').open('w') as out:
    print('''# Public file integrity

SHA-256 over the exact bytes, paths relative to the task directory. All files are plain text. No archives, external links, identifying provenance, usernames, host/group identifiers, shared paths or mirror URLs were found in the task files. The anonymous build context contains the CPU pipeline and one interface-only smoke case. Keep the source citation and MIT notice in the private distribution record.

```text''',file=out)
    for f in sorted([t/'task.toml',t/'instruction.md',*(t/'environment').rglob('*')]):
        if f.is_file():
            print(sha256(f.read_bytes()).hexdigest(),f.relative_to(t),sep='  ',file=out)
    print('```',file=out)
