from pathlib import Path
import re,hashlib,ast,sys,json
from harbor.models.task.task import Task

here = Path(__file__).resolve().parent
task = here.parents[1]/"tasks"/here.name
cfg = Task(task).config
assert cfg.environment.gpus==0 and cfg.verifier.timeout_sec==600
assert cfg.agent.timeout_sec==3600
public = [task/"instruction.md",task/"task.toml"]+sorted(p for p in (task/"environment").rglob('*') if p.is_file())
manifest=[]
for p in task.rglob('*'):
    assert not p.is_symlink()
    if not p.is_file():
        continue
    s=p.read_text()
    if p.suffix=='.py' and p.name!='methods.py':
        ast.parse(s)
    elif p.name=='methods.py':
        ast.parse("class Decoder:\n"+s)
    assert not re.search(r"zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|miccai|miart|10\.\d{4,}/|synthrct|rctsynth|scalable conditional deformation",s,re.I),p
    if p.name!="NOTICE":
        assert not re.search(r"guija|malpica|rodriguez|tomas|norberto|blanca",s,re.I),p
    assert p.suffix not in (".gz",".zip",".pyc"),p
assert (task/"tests/NOTICE").read_bytes()==(here/"upstream-repo/LICENSE").read_bytes()
for p in public:
    manifest.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(task)}")
(here/"PUBLIC-HANDOFF.md").write_text("""# Public handoff

SHA-256 over every regular file of the public build context, the task instructions and task configuration. Paths are relative to the task root.

```text
"""+"\n".join(manifest)+"""
```

Public files inspected for paper, author, venue, repository, host, account, shared-path and mirror identifiers. Zero public provenance or anonymity matches. No archives or symlinks. The build context has one tiny interface-only smoke input. No test data, weights, solutions or private reports are copied into the image. The original MIT notice travels with the private verifier, outside the public build context. Harbor 0.28.0 accepted the task configuration and test layout. CPU only.
""")
print(*manifest,sep="\n")
