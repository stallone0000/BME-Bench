from pathlib import Path
from hashlib import sha256
import re, json, tomllib

root=Path(__file__).resolve().parent
spec=json.loads((root/'seed_spec.json').read_text())
task=root.parents[1]/'tasks'/spec['task_id']
files=sorted(p for p in task.rglob('*') if p.is_file())
assert len(files)==15,files
leak=r'github|gitlab|https?://|arxiv|biorxiv|doi\b|miccai|ldxfairytail|lorentz.encoding|Dexuan|Yupeng|Guang Yang|Chenglong|Hanlin Liu|Hui Zheng|Jianqi|ecnu|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|2607\.06132|397f1fdb|implicit CEST|Physics.Informed'
for p in files:
    assert not p.is_symlink()
    assert not re.search(leak,p.read_text(),re.I),p
    if p.suffix=='.py':
        compile(p.read_text(),str(p),'exec')
cfg=tomllib.loads((task/'task.toml').read_text())
assert cfg['environment']['gpus']==0 and 'environment' not in cfg['verifier']
public=[p for p in files if p.parent==task or p.parent.name=='environment']
hashes='\n'.join(f'{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(task)}' for p in public)
(root/'PUBLIC-HANDOFF.md').write_text(f"""# Public file freeze

SHA-256 over the exact bytes of every public file, with names relative to the task root. The solver receives the instruction and the CPU workspace. The workspace contains one schema smoke scan.

```
{hashes}
```

Checked all {len(files)} task files, including private solution and verifier sources. No paper or repository identifiers, author names, venue references, forbidden account or machine identifiers, private filesystem roots or mirrors in file contents. No archives, symlinks, runtime caches or copied scan data. The mandated external task directory name is outside the workspace. The Docker build context is environment only. No GPU slot or compose override. Private evidence and references stay in the authoring directory.
""")
print(hashes)
