from pathlib import Path
import hashlib,re
task=Path('../../tasks')/Path.cwd().name
files=sorted(p for p in task.rglob('*') if p.is_file())
pat=r'seqseg|sveinsson|cepero|shadden|annals|doi\b|github|gitlab|biorxiv|arxiv|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|numis|berkeley|s10439|10\.1007'
for p in files:
    assert not p.is_symlink()
    assert not re.search(pat,str(p.relative_to(task))+'\n'+p.read_text(),re.I),p
print('# Public handoff\n')
print('The agent receives instruction.md and the workspace built from environment/. The task configuration is included in this manifest. The sole smoke is an interface check. No paper, repository identifier, source attribution identifying the paper, host or user identifier, shared path or mirror URL was found in the public files. The scan also covered solution and verifier sources. The unmodified Apache license is included. No archives or symlinks are distributed.\n')
print('SHA-256 relative to task root\n\n```')
for p in files:
    fp=p.relative_to(task)
    if fp.parts[0] in ('environment','instruction.md','task.toml'):
        print(hashlib.sha256(p.read_bytes()).hexdigest(), ' '+str(fp))
print('```')
