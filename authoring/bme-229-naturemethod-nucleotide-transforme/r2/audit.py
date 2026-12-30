import ast
import hashlib
import itertools
from pathlib import Path
import re
import sys
import tomllib
from importlib.metadata import version
from harbor.models.task.config import TaskConfig

t = Path('../../tasks')/Path.cwd().name
task = TaskConfig.model_validate(tomllib.loads((t/'task.toml').read_text()))
assert version("harbor") == '0.28.0'
assert (task.environment.cpus,task.environment.gpus,task.verifier.timeout_sec)==(2,0,600.)
def body(p,c):
    z=ast.parse(p.read_text())
    f=next(f for f in next(s for s in z.body if isinstance(s,ast.ClassDef) and s.name==c).body if isinstance(f,ast.FunctionDef) and f.name=='tokenize')
    return [ast.dump(a) for a in f.body[1:]]
assert body(Path('upstream-repo/nucleotide_transformer/tokenizers.py'),'NucleotidesKmersTokenizer') == body(t/'environment/tokenizers.py','KmersTokenizer')
banned=r'nucleotide.?transform|dalla.torre|gonzalez|mendoza|lopez|pierrot|grzywaczewski|oteri|dallago|trop\b|sirelkhatim|richard\b|skwark|beguir|carranza|nature methods|biorxiv|arxiv|doi\b|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun'
files=[]
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if p.is_dir():continue
    data=p.read_text()
    assert not re.search(banned,data,re.I), p
    if p.suffix=='.py': ast.parse(data)
    if p.relative_to(t).parts[0] in ('environment','instruction.md','task.toml'):
        files.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}')
import subprocess
def limits(p):
    d={s.targets[0].id:ast.literal_eval(s.value) for s in ast.parse(p.read_text()).body if isinstance(s,ast.Assign) and isinstance(s.targets[0],ast.Name) and s.targets[0].id in ['POOLED_LIMITS','WORST_LIMITS']}
    return d['POOLED_LIMITS'],d['WORST_LIMITS']
pool,worst=limits(t/'tests/replay_worker.py')
assert (pool,worst)==limits(t/'tests/verify_driver.py')
rows=[line.split('|') for line in (t/'environment/CONTRACT.md').read_text().splitlines() if line.startswith('| ')][1:]
assert len(rows)==6 and len(pool)==len(worst)==6
for r in rows:
    assert float(r[2])==pool[r[1].strip()] and float(r[3])==worst[r[1].strip()]
for p in (t/'tests/pristine').glob('*.py'):
    assert (t/'environment'/p.name).read_bytes()==p.read_bytes()
for p in list(t.rglob('*.sh'))+list(Path('a-controls').glob('*.sh')):
    subprocess.run(['bash','-n',p],check=True)
    assert p.stat().st_mode&0o111,p
for p in (t/'tests').rglob('*'):
    if not p.is_file():continue
    clean=lambda x:re.sub(r'^OFFSET = \d+$','OFFSET',x.read_text(),flags=re.M)
    assert clean(Path('r2/validation')/p.relative_to(t/'tests'))==clean(p)
assert len(files)==8
Path('PUBLIC-HANDOFF.md').write_text('''# Round 2 public handoff

Implement only the marked static method in layers.py. The contract defines the causal panel, bank writes and coefficient locks, per-view cache and interval evidence, numerical checks, six fidelity metrics, repeatability and resource ceilings. The smoke panel checks only the reduced interface and forward path. Use the eight files below for independent verification. Paths are relative to the task root.

```text
'''+ '\n'.join(files)+'''
```

The hashes use SHA-256. The environment retains the applicable corporate copyright and license. The build context contains no scored fixtures, controls or solutions.
''')
print('Public files',len(files),'paired limits',len(rows),'Harbor',version('harbor'),'tokenizer AST verified')
