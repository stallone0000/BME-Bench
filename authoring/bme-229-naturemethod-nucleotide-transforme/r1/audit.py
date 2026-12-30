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
v=(t/'tests/worker.py').read_text()
limits,caps=[ast.literal_eval(s) for s in re.findall(r'^(?:POOLED|WORST)_LIMITS = dict\(zip\(AXES, (.*)\)\)',v,re.M)]
rows=[line.split('|') for line in (t/'environment/CONTRACT.md').read_text().splitlines() if line.startswith('| ')][1:]
assert [float(r[2]) for r in rows]==limits and [float(r[3]) for r in rows]==caps
for p in list(t.rglob('*.sh'))+list(Path('a-controls').glob('*.sh')):
    subprocess.run(['bash','-n',p],check=True)
    assert p.stat().st_mode&0o111
for name in ('calibration','validation'):
    suite=Path('r1')/name
    for p in (t/'tests').iterdir():
        clean=lambda x:re.sub(r'^OFFSET = \d+$','OFFSET',x.read_text(),flags=re.M)
        assert clean(suite/p.name)==clean(p)
assert len(files)==8
Path('PUBLIC-HANDOFF.md').write_text('''# Round 1 public handoff

The public surface consists of these eight files. SHA-256 paths are relative to the task root.

```text
'''+ '\n'.join(files)+'''
```

The only submission region is the static compiler in layers.py. The public smoke uses a single reduced panel. CONTRACT.md specifies the causal interface, deployed row update, bank and admission rules, conservation, metrics, repeatability and resource limits. Hidden streams, controls, implementation and evidence stay outside the build context.

The task passes the source and host identifier scan. Adaptations retain their required corporate copyright and generic license notice. Harbor 0.28.0 accepts the two-CPU configuration. All twelve published limits agree with the private verifier.
''')
print('Audit passed for',len(files),'public files and',len(rows),'axes')
