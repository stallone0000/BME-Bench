"""Public export, source and anonymity checks."""
from pathlib import Path
import hashlib,re
r=Path(__file__).resolve().parent
a=r.parent
task=r.parents[2]/'tasks'/a.name
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files=sorted(p for p in task.rglob('*') if p.is_file())
assert len(files)==17
assert not any(p.is_symlink() for p in task.rglob('*'))
public=[p for p in files if p.parent.name not in ('solution','tests')]
assert len(public)==9
manifest=''.join(f'{digest(p)}  {p.relative_to(task)}\n' for p in public)
image=(r/'image.log').read_text()
assert 'aarch64' in image
for p in public:
    if p.parent.name=='environment' and p.name!='Dockerfile':
        assert f'{digest(p)}  {p.name}' in image
for p in files:
    assert not re.search(r'(?i)https?://|github|platinum.pedigree|porubsky|dashnow|sasani|bme-130|spark-7873|zhousongtang|labdata|/home/|/data/shared|mirror|10\.1038|prefetched|nature\.com|harbor-jobs|e12aca6b',p.read_text()),p
    if p.suffix=='.py':
        compile(p.read_text(),str(p),'exec')
for line in (r/'recovery.log').read_text().splitlines()[-2:]:
    name,size,sha=line.split()
    path=a/'a-controls'/'r1_winner'/name
    assert digest(path)==sha and path.stat().st_size==int(size)
print('Verified 17 task sources, recovered winner files, public image files and anonymity scan.')
(a/'PUBLIC-HANDOFF.md').write_text('''# Round 2 public file integrity

The nine public SHA-256 digests are relative to the task root.

```text
'''+manifest+'''```

The offline ARM64 image uses two CPUs and no GPU. The two edit boundaries, installed pedigree operators, protected driver and three output arrays are unchanged. The contract now defines core donor changes, flanking comparisons, conversion windows, mutation recurrence, offspring observations, resource limits and all six losses for each of five scopes.

The workspace includes a single interface check. Its seven files were checked inside the image. The build context contains no tests, answers, distributions, private paths, symlinks or bytecode.
''')
