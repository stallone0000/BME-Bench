from pathlib import Path
import hashlib, re, os, tomllib, ast

root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
files=sorted(p for p in task.rglob('*') if p.is_file())
public=[p for p in files if p.parent==task or 'environment' in p.parts]
bad=re.compile(r"(?i)github|gitlab|https?://|\bdoi\b|arxiv|biorxiv|10\.1109|2612\.24084|Jeong|Sungwoo|Seongkwan|Seong-Eun|ieee|jbhi|wa976|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|mixstyle|smartphone-based|\.edu|76e1f925")
for p in files:
    assert not p.is_symlink()
    raw=p.read_text()
    assert not bad.search(raw), (p,bad.search(raw))
    if p.suffix=='.py':
        ast.parse(raw)
for p in ('solution/solve.sh','tests/test.sh'):
    assert os.access(task/p,os.X_OK)
config=tomllib.loads((task/'task.toml').read_text())
assert config['environment']['gpus']==0 and 'environment' not in config['verifier']
assert not list(task.rglob('*.yaml'))
def line(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task))
lines=[line(p) for p in public]
(root/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

All '''+str(len(public))+''' public files were hashed from the task root. Every one of the '''+str(len(files))+''' task files was checked as text, including tests and solution. The attribution and host-identifier scan found zero matches. Manual review found no citation, repository link, author identity, internal path or mirror. There is one interface smoke and no public stress data, archives, links or private reports. The second in-image copy of the starter supplies the immutable measurement reference. The manifest covers both copies.

## SHA-256

```text
'''+'\n'.join(lines)+'\n```\n')
(root/'all.sha256').write_text('\n'.join(line(p) for p in files)+'\n')
print(len(files),len(public))
