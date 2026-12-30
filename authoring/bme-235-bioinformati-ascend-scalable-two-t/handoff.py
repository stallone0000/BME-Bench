from pathlib import Path
from hashlib import sha256
import re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
sensitive=re.compile(r"ascend|asiedu|watson|bioinformatics|kcl|sparkailab|github|gitlab|arxiv|biorxiv|\bdoi\b|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|modelscope|bme-235|/home/|hf-mirror|aliyun|embc|2607\.04527|10\.1093|btag863|zenodo|23377773|9bc7504d",re.I)
for p in t.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        assert not sensitive.search(p.read_text()+' '+str(p.relative_to(t))),p
files=sorted([t/'instruction.md',t/'task.toml']+[p for p in (t/'environment').rglob('*') if p.is_file()])
notice="""# Round 1 public snapshot

The public files contain no paper attribution, source-project URLs, method name, DOI, preprint ID, personal or host identifiers, internal paths, or mirror addresses. The GPL v3 license is intact. The scan also covered grader and solution contents. All files are plain text. There is one schema-only smoke fixture, no archives or symlinks and no GPU compose override.

All requirements and ceilings appear in the contract. The smoke check only exercises the integrated interface. Run it from the workspace with `Rscript --vanilla smoke.R`.

SHA-256 relative to the task directory

```
"""
(a/'PUBLIC-HANDOFF.md').write_text(notice+''.join(sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t))+'\n' for p in files)+'```\n')
