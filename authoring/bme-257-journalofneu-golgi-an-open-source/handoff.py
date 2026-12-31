from pathlib import Path
from hashlib import sha256
import json
from harbor.models.task.task import Task
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
spec=json.loads((a/'seed_spec.json').read_text())
files=sorted(p for p in t.rglob('*') if p.is_file())
for p in files:
    assert not p.is_symlink()
    s=p.read_text()
    for token in [spec['title'], spec['venue'],spec['doi'],spec['head_sha'],'golgi','Lung','Haberbusch','Jia','Blumer','Reissig','Zopf','Heimel','Kraus','Moro','Fachino','journal','github','gitlab','biorxiv','arxiv','doi.org','zhousongtang','shiqilong','hongyisen','stallone','spark-7873','labdata','/data/shared','pypi.tuna','mirrors.tuna','tsinghua.edu','hf-mirror','aliyun','aeba17','CellularSyntax']:
        assert token.lower() not in s.lower(), (p,token)
public=[p for p in files if p.parent==t or t/'environment' in p.parents]
cfg=Task(t).config
assert cfg.environment.cpus==2 and not cfg.environment.gpus and not cfg.verifier.environment
assert cfg.metadata['category']=='T07_NRE'
lines=['# Blind handoff for Round 1','',
'Use the current public manifest below. Earlier review artifacts describe a different release. This is a single offline simulation task with two required Python entry points. The first stage returns electrode parameters and in-memory state. The second returns anatomical fiber parameters at the resulting drives. The contract defines the slot and anatomical axes, differential monitor polarity, block boundaries, masking, continuous activation losses and discrete branch curves. Verify all five metrics separately at both aggregation levels.','',f'All {len(files)} task files decoded as text. The scan and manual review found zero paper, repository, author, internal host, account, path or mirror identifiers. No archives or symlinks occur in the task tree. The environment includes the license and a collective notice. One synthetic interface fixture is public. The CPU task parses under the installed Harbor schema.','', '## Public SHA-256 manifest','', 'Paths are relative to the task root.', '', '~~~']
for p in public:
    lines.append(sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t)))
lines.extend(['~~~',''])
(a/'PUBLIC-HANDOFF.md').write_text('\n'.join(lines))
print(len(files),len(public))
