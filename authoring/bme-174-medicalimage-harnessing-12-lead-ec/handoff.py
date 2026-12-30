from pathlib import Path
import re, hashlib, tomllib, ast
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
sel=[t/'instruction.md',t/'task.toml']+sorted((t/'environment').rglob('*'))
for f in t.rglob('*'):
 if f.is_dir():continue
 assert f.is_file() and not f.is_symlink()
 s=f.read_text()
 assert not re.search(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|github|gitlab|doi\.org|arxiv|biorxiv|10\.1016|medical image analysis|harnessing 12|cardiac.digital.twin|zenodo',s,re.I),f
 if f.name!='LICENSE':
  assert not re.search(r'\b(camps|wang|doste|berg|holmes|lawson|tomek|burrage|bueno-orovio|rodriguez)\b',s,re.I),f
 if f.suffix=='.py':ast.parse(s)
 if f.suffix=='.toml':tomllib.loads(s)
assert (t/'tests/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
with (a/'PUBLIC-HANDOFF.md').open('w') as fd:
 print('''# Public file inventory

The following paths are relative to the task directory. SHA-256 covers every file in environment/ as well as instruction.md and task.toml. Source and text review found zero public paper, repository, author or venue identifiers and zero private names, host paths, groups, mirror URLs or archive metadata. The build copies only the Python workspace and contract. The private verifier distribution carries the original MIT notice. No test data, answer or hidden regime is in the image.

```text''',file=fd)
 for f in sel:
  print(hashlib.sha256(f.read_bytes()).hexdigest(),f.relative_to(t),sep='  ',file=fd)
 print('```',file=fd)
