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
for line in (r/'recovered.log').read_text().splitlines():
    _,name,sha,size=line.split()
    path=a/'a-controls'/'r0_winner'/name
    assert digest(path)==sha and path.stat().st_size==int(size)
print('Verified all task sources, recovered winner files, public image files and anonymity scan.')
(r/'handoff.md').write_text('''# Public file integrity

The nine public files have these SHA-256 digests relative to the task root.

```text
'''+manifest+'''```

The offline ARM64 image contains the unmodified pedigree operators, protected driver, license terms, contract and one shape and probability smoke check in the workspace. The task uses two CPUs and zero GPUs. The interface and the two editable boundaries remain in place. Use the current contract for the phase, evidence, resource and scoring rules.

The task tree contains no identifiers for the study, authors, repository, account, host or mirror. The build context contains no private inputs, calibration data, tests, solution, controls, symlinks or bytecode. Workspace file hashes were checked inside the image.
''')
