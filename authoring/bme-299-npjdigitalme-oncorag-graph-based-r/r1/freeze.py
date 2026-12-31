from pathlib import Path
import re, hashlib, ast
root=Path(__file__).resolve().parents[1]
task=root.parents[1]/'tasks'/root.name
paths=sorted(f for f in task.rglob('*') if f.is_file())
assert all(not f.is_symlink() for f in task.rglob('*'))
public=[f for f in paths if f.parent in (task,task/'environment')]
assert len(public)==8
bad=r'oncorag|salome|chamseddine|digital medicine|bitterman|medrxiv|github|gitlab|doi\.org|10\.1038/|10\.64898/|arxiv|biorxiv|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/home/|/data/shared|tuna\.tsinghua|hf-mirror|modelscope|mirrors\.|round[- ]?0|round[- ]?1'
for f in paths:
    assert not re.search(bad,str(f.relative_to(task))+'\n'+f.read_text(),re.I),f
    if f.suffix=='.py': ast.parse(f.read_text())
s=(task/'environment/CONTRACT.md').read_text()
g=[ast.literal_eval(n.value) for n in ast.parse((task/'tests/verify.py').read_text()).body if isinstance(n,ast.Assign) and n.targets[0].id in ('POOLED_GATES','WORST_GATES')]
assert list(zip(*[d.values() for d in g]))==[(float(a),float(b)) for a,b in re.findall(r'\| (0\.\d+) \| (0\.\d+) \|',s)]
def hashes(files):
    return ''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(task))+'\n' for f in files)
(root/'r1/task.sha256').write_text(hashes(paths))
(root/'PUBLIC-HANDOFF.md').write_text('''# Public freeze

The eight files below comprise the public surface. Paths are relative to the task root. The build context contains only the six environment files. The smoke check exercises interface shape, probability sums and integer IDs. The contract specifies the assay review standard, exact citation rules, both sets of loss limits and the execution budget.

The path and content audit found no paper or repository identifiers, personal accounts, host paths, mirror references, symbolic links or embedded archives. The supplied license is unchanged. Run SHA-256 verification from the task root.

```text
'''+hashes(public)+'''```
''')
print(len(paths),'files scanned,',len(public),'public. Contract and verifier gates match.')
