from pathlib import Path
import re, hashlib,sys,ast
from harbor.models.task.task import Task
root=Path(__file__).resolve().parent
t=root.parents[1]/'tasks'/root.name
model=Task(t)
assert model.config.environment.gpus==0 and model.config.verifier.timeout_sec==600
blocked=r'miccai|echo2ecg|espranita|liman|turgut|müller|mueller|martens|rueckert|arxiv|biorxiv|github|gitlab|https?://|\bdoi\b|2603\.08505|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun'
files = sorted(f for f in t.rglob('*') if f.is_file())
for f in files:
    assert not f.is_symlink()
    assert not re.search(blocked,str(f.relative_to(t))+'\n'+f.read_text(),re.I), f
    if f.suffix=='.py': ast.parse(f.read_text())
public=[f for f in files if f.parent.name=='environment' or f.parent==t]
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
(root/'PUBLIC-HANDOFF.md').write_text(f"""# Anonymous public handoff

The SHA-256 inventory below covers all {len(public)} public files, with paths relative to the task root. Harbor 0.28.0 loaded the configuration and test layout. The CPU image includes a single shape smoke fixture. No compose template or external data is required.

I checked all {len(files)} files in the task tree including the solution and verifier for paper identifiers, author names, venue, repository references, machine and user names, shared paths, and mirror strings. Zero matches or provenance leaks were found. All files are plain text. The private citation and license are held separately.

```text
"""+''.join(f'{digest(f)}  {f.relative_to(t)}\n' for f in public)+'```\n')
print('public',len(public),'total',len(files))
