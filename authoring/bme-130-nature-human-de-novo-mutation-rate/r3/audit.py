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
    assert not re.search(r'(?i)https?://|github|platinum.pedigree|porubsky|dashnow|sasani|bme-130|spark-7873|zhousongtang|labdata|/home/|/data/shared|shiqilong|hongyisen|stallone|gitlab|tuna|tsinghua|aliyun|biorxiv|arxiv|nature|mirror|10\.1038|prefetched|nature\.com|harbor-jobs|e12aca6b',p.read_text()),p
    if p.suffix=='.py':
        compile(p.read_text(),str(p),'exec')
for line in (a/'r2/recovery.log').read_text().splitlines()[-2:]:
    name,size,sha=line.split()
    path=a/'a-controls'/'r1_winner'/name
    assert digest(path)==sha and path.stat().st_size==int(size)
print('Verified 17 task sources, recovered winner files, public image files and anonymity scan.')
(a/'PUBLIC-HANDOFF.md').write_text("""# Public file integrity

These nine SHA-256 digests are relative to the task root. The ARM64 workspace files match the image. The public material and full task tree passed the provenance and anonymity scan. No paper identifiers, upstream links, private names, host paths or mirror addresses were found.

```text
"""+manifest+"""```

The contract gives the full sampling ranges for all 32 combinations of five factors, including window-edge outages, clone probabilities, dropout, sibling counts and boundary cases. Each of ten factor levels contains 960 chromosomes. Use the same six losses in every level and the pooled set of 1920. The workspace contains only one tiny interface check. Seeds and realized panels remain private. Execution is offline on two CPUs with no GPU.
""")
import ast
score=ast.parse((task/'tests/score.py').read_text())
scope,metrics,values = [n.value for n in score.body if isinstance(n,ast.Assign)]
rows=[line.strip('|').split('|') for line in (task/'environment/CONTRACT.md').read_text().splitlines()[-11:]]
assert [row[0].strip() for row in rows]==ast.literal_eval(scope)
assert [list(map(float,row[1:])) for row in rows]==ast.literal_eval(values.args[0])
assert len(ast.literal_eval(metrics))==6
print('All 66 published ceilings agree with the verifier.')
