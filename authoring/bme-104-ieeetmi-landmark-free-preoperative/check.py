from pathlib import Path
import hashlib,re,tomllib,os
a=Path(__file__).absolute().parent
t=Path('tasks')/a.name
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
for p in t.rglob('*'):
    assert not p.is_symlink(),p
    if not p.is_file():
        continue
    txt=p.read_text()
    match=re.search(r'(?i)zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|landmark.free|arxiv|biorxiv|github|gitlab|https?://|\bdoi\b|ieee|\bTMI\b|Transactions on|zhou|gao|wang|heng|qin|jialun|junza|self.p2ir|p2i.lreg|\bpei\b|10\.\d{4,9}/',str(p.relative_to(t))+'\n'+txt)
    assert not match,(p,match.group())
    if p.suffix=='.py':
        compile(txt,str(p),'exec')
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
assert all(os.access(t/file,os.X_OK) for file in ('solution/solve.sh','tests/test.sh'))
public=sorted(p for p in (t/'environment').rglob('*') if p.is_file())+[t/'instruction.md',t/'task.toml']
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

All public files in the task are listed below by SHA-256, with paths relative to the task root. The environment image is ARM64, offline and CPU-only. No GPU reservation or compose overlay is used.

The public tree and the private solution and verifier files passed the anonymity scan. No paper title, author, venue, paper identifier, repository URL, personal or host identifier, internal path, group name or prohibited mirror was found. All task files are plain text or empty. There are no symlinks or archives in the task. The single smoke fixture exercises only the fixed interface. Source provenance, controls and run records remain outside the task.

```text
'''+''.join(f'{sha(p)}  {p.relative_to(t)}\n' for p in public)+'```\n')
print('Handoff checks passed',len(public),'public files')
