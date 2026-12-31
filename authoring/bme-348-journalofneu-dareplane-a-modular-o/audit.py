"""Rebuild private manifest and inspect the shipped tree."""
from pathlib import Path
from hashlib import sha256
import json, re, ast, tomllib
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
config=tomllib.loads((t/'task.toml').read_text())
assert config['metadata']['category']=='T07_NRE'
assert 'environment' not in config['verifier'] and not config['environment'].get('gpus')
pattern=r'Dold|pereira|sajonz|coenen|thielen|janssen|tangermann|dareplane|journal|10\.1088|arxiv|biorxiv|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|https?://'
lines=[]
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file(): continue
    x=p.read_text()
    assert not re.search(pattern,x,re.I),p
    if p.suffix==".py": ast.parse(("class Speller:"+chr(10) if p.name=="decoder.py" else "")+x)
    if p.suffix=='.sh': assert p.stat().st_mode & 0o111
    if p.parent.name=='environment' or p.parent==t:
        lines.append(f'{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}')
assert len(lines)==7
cases=sorted((a/'heldout').glob('*'))
for p in cases:
    assert p.read_text().replace('2001947552','132947')==(t/'tests'/p.name).read_text()
contract=(t/'environment/CONTRACT.md').read_text()
limits=[tuple(map(float,row)) for row in re.findall(r'^\| [^|]+ \| ([\d.]+) \| ([\d.]+) \|$',contract,re.M)]
src=(t/'tests/verify.py').read_text()
assert len(limits)==6
for key,col in zip(['limits','worst'],zip(*limits)):
    assert f'{key} = np.array({list(col)})' in src
manifest='''# Blind handoff

The following SHA-256 manifest covers every file in environment/ plus the two task-root files. Paths are relative to the task directory. The single public smoke check tests the interface only.

All task files were checked as plain text, including private tests and reference code. No identifying citations, named authors, source links, internal user or host names, storage paths or mirror URLs were found. There are no archives or symlinks in the task. The original notice and source record remain in the private authoring bundle.

```text
'''+ '\n'.join(lines)+'\n```\n'
(a/'PUBLIC-HANDOFF.md').write_text(manifest)
print(manifest)
