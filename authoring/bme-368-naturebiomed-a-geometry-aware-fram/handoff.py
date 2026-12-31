import hashlib
import re
from pathlib import Path
from harbor.models.task.config import TaskConfig
import tomllib

a=Path(__file__).resolve().parent
t=a.parent.parent/'tasks'/a.name
c=TaskConfig.model_validate(tomllib.loads((t/'task.toml').read_text()))
assert c.environment.gpus==0 and c.environment.cpus==2 and c.verifier.timeout_sec==600
names=r'Song Wang|Kexin Lou|Chen Wei|Zhiyuan Sheng|Jiahao Tang|Kaining Peng|Xinke Shen|Shuhao Mei|Liang Chen|Dongfeng Gu|Quanying Liu'
bad=r'github|gitlab|arxiv|biorxiv|doi\b|10\.1038|2604\.25592|nature biomedical|geometry.aware framework|sustech|ncclab|\bGBFs?\b|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|https?://|'+names
for p in t.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        assert not re.search(bad,str(p.relative_to(t))+'\n'+p.read_text(),re.I),p
        if p.suffix=='.py':
            compile(p.read_text(),str(p),'exec')
files=[t/'instruction.md',t/'task.toml',*(p for p in (t/'environment').rglob('*') if p.is_file())]
manifest=['# Public handoff','', 'SHA-256, relative to the task root. All public files are included.','', '~~~']
for p in sorted(files):
    manifest.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t)))
manifest.extend(['~~~','', 'All task paths and file contents were reviewed and scanned for provenance, identifying names, upstream links, infrastructure names, shared paths and mirror addresses. No matches. No archive metadata or symlink targets are shipped. The solver receives one artificial shape check. No solution, control, seed, stress fixture or private source ledger enters the image.', '', 'The parent distribution must retain the accompanying BSD notice in UPSTREAM-LICENSE outside the solver view. Harbor 0.28.0 parsed the CPU configuration.'])
(a/'PUBLIC-HANDOFF.md').write_text('\n'.join(manifest)+'\n')
