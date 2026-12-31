from pathlib import Path
import hashlib,re,json,tomllib,ast,statistics
a=Path(__file__).resolve().parent
t=a.parent.parent/'tasks'/a.name
meta=tomllib.loads((t/'task.toml').read_text())
assert meta['environment']['gpus']==0 and 'environment' not in meta['verifier']
ban=r'physiowave|chen|benatti|benini|guan|yawei|arxiv|biorxiv|doi|github|gitlab|ieee|neurips|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun'
files=sorted(p for p in t.rglob('*') if p.is_file())
for p in files:
    assert not re.search(ban,p.read_text()+str(p.relative_to(t)),re.I),p
    if p.suffix=='.py':ast.parse(p.read_text())
pub=[p for p in files if p.parent in (t,t/'environment')]
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

The public surface consists of the following files. SHA-256 paths are relative to the task directory. The Docker build context is limited to environment. Only Python modules and the contract are copied. The single smoke session checks interface shape, ranges and missing-contact handling. No stress fixtures, grading code or reference files are copied.

Review of the public files and a case-insensitive scan of all task file names and contents found zero paper identifiers, attribution or repository links, private machine identifiers, personal account names, shared paths or mirror URLs. There are no archives. Keep the private provenance and upstream notice with the benchmark distribution outside the agent view.

```text
'''+''.join(f'{digest(p)}  {p.relative_to(t)}\n' for p in pub)+'```\n')
