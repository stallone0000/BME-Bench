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
v=(t/'tests/verify.py').read_text()
limits,caps=[ast.literal_eval(s) for s in re.findall(r'^(?:LIMIT|WORST) = np.array\((.*)\)',v,re.M)]
rows=[line.split('|') for line in (t/'environment/CONTRACT.md').read_text().splitlines() if line.startswith('| ')][1:]
assert [float(r[2]) for r in rows]==limits and [float(r[3]) for r in rows]==caps
for p in (t/'tests').iterdir():
    assert (Path('blind')/p.name).read_text()==p.read_text().replace('SEED = 19887','SEED = 89211357')
Path('PUBLIC-HANDOFF.md').write_text('''# Public handoff

SHA-256 from the task root, including all build-context files.

```text
'''+ '\n'.join(files)+'''
```

Checked all task files for paper title, names, venue, identifiers, repository links, personal names, host and storage identifiers, and mirror domains. Zero matches. Retained the required corporate copyright and generic license link on source adaptations. No source repository or paper links, private directories, generated archives, checkpoints, or test data enter the image. One smoke invocation checks the forward path and interface. Harbor 0.28.0 parsed the CPU task configuration. The public limits match the verifier arrays. The tokenizer method body matches the pinned source by AST after omitting its docstring.
''')
print('public files:',len(files))
