import hashlib
import pathlib
import json
import re
import tomllib

a = pathlib.Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
patterns = r"nierop|nolan|stevens|sloun|IEEE|TMI\b|arxiv|github|gitlab|https?://|doi\b|patient-adaptive|cognitive ultrasound|CASL|ulsa|zea\b|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|2508\.08782|3691009|5f57aba"
hashes = {}
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file(): continue
    rel=p.relative_to(t)
    s=p.read_text()
    m=re.search(patterns,s,re.I)
    assert not m,(rel,m.group())
    if p.suffix=='.py': compile(s,str(p),'exec')
    if rel.parts[0] not in ('solution','tests'):
        hashes[str(rel)]=hashlib.sha256(p.read_bytes()).hexdigest()
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
fixed={pathlib.Path(k).name:v for k,v in hashes.items() if k.startswith('environment/') and pathlib.Path(k).name not in ('selection.py','perception.py','Dockerfile')}
(a/'fixed.json').write_text(json.dumps(fixed,indent=2))
(a/'PUBLIC-HANDOFF.md').write_text('''# Dual receive sector scanner · Round 1

CPU-only build. The ordered batch assigns four calibrated lines followed by eight fast lines. Only the calibrated lines are projected. The full scoring and timing contract is in environment/CONTRACT.md. The scanner executes both implementation modules in process. Use the fixed agent, buffer and entropy files when evaluating. All public files and the solution tree were checked for source identities, host and user identifiers, paths, mirrors, links and archives. No provenance or anonymity leaks found. No symlinks, bundled data or archives in the task tree.

## SHA-256 relative to the task root

```text
'''+''.join(f'{v}  {k}\n' for k,v in hashes.items())+'''```
''')
print('public files:',len(hashes))
