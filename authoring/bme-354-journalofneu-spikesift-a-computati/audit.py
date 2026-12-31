from pathlib import Path
import hashlib, re, sys
from harbor.models.task.task import Task
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
harbor=Task(task)
assert harbor.config.environment.gpus==0 and harbor.config.verifier.environment is None
leaks=re.compile(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua.edu|hf-mirror|aliyun',re.I)
source=re.compile(r'spikesift|georgiadis|petrantonakis|journal of neural engineering|10\.1088|adee48|2504\.01604|arxiv|biorxiv|github|gitlab|zenodo',re.I)
entries=[]
for file in sorted(task.rglob('*')):
    assert not file.is_symlink()
    if file.is_dir():continue
    path=str(file.relative_to(task))
    s=file.read_text()
    assert not leaks.search(s),path
    if path!='tests/NOTICE':
        assert not source.search(s),path
    if path.startswith("environment/") or path in ['instruction.md','task.toml']:
        entries.append(hashlib.sha256(file.read_bytes()).hexdigest()+'  '+path)
assert (task/'tests/NOTICE').read_bytes()==(root/'upstream-repo/LICENSE').read_bytes()
(root/'PUBLIC-HANDOFF.md').write_text("""# Public handoff

The public set is exactly the manifest below. Paths are relative to the task directory. SHA-256 covers the original bytes, including the empty package initializer. No archives or links are present in the task. Harbor 0.28.0 parsed the task and located the verifier.

Public content inspection and a case-insensitive scan found zero citation, author, repository, host, username, group, storage-path or mirror disclosures. No solution, hidden phantom, regime settings, verifier or attribution file is copied into the workspace. The exact MIT notice travels with the full bundle in tests/NOTICE and must remain with it. Keep the full bundle together for redistribution. The separate authoring tree is private.

```
"""+'\n'.join(entries)+'\n```\n')
print(len(entries),'public files')
