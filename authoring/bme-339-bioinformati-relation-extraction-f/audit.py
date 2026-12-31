from results import root,task
import hashlib,re
from harbor.models.task.config import TaskConfig
files=sorted([task/'instruction.md',task/'task.toml',*task.joinpath('environment').rglob('*')])
cfg=TaskConfig.model_validate_toml((task/'task.toml').read_text())
assert cfg.environment.cpus==2 and cfg.environment.gpus==0 and cfg.verifier.timeout_sec==600
pattern=r'\b(Choi|Gu|Zong|Lain|Zaikis|Rowlands|Rei|Beck|Posma|Donghee|Yajie|Joram|CoDiet|recode|cocos|bioinformatics|EMBC|bioRxiv|arxiv|doi)\b|btag439|709244|10\.1093|https?://|github|gitlab|omicsnlp|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua|hf-mirror|aliyun|4d359ff54'
for f in task.rglob('*'):
    assert not f.is_symlink()
    if f.is_file():
        assert f.suffix in ('.sh','.toml','.md','.py') or f.name=='Dockerfile'
        match=re.search(pattern,f.read_text(),re.I)
        assert not match,(f,match)
s=['# Public handoff','', 'The following SHA-256 digests cover the complete agent-visible task, with paths relative to the task root. Harbor parsed the CPU configuration. A recursive scan and review found no paper or repository identifiers, author names, venue, URLs, host-specific identifiers, mirror paths or provenance disclosures. There are no archives, links, caches or binary assets. The only public fixture is the two-row interface smoke check.','', '```text']
for f in files:
    if f.is_file():
        s.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(task)))
(root/'PUBLIC-HANDOFF.md').write_text('\n'.join(s+['```','']))
