from pathlib import Path
import hashlib,re
a=Path(__file__).resolve().parent
task=a.parent.parent/'tasks'/a.name
for path in task.rglob('*'):
    assert not path.is_symlink()
    if not path.is_file():
        continue
    s=path.read_text()
    assert not re.search(r'https?://|github|gitlab|arxiv|biorxiv|\bdoi\b|10\.1038|10\.21203|nature biotech|Inferring gene regulatory networks|Continuous lifelong learning|Qiuyue|Yuan|Zhana|Duren|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun',s,re.I), path
    if path.name!='LICENSE':
        assert not re.search('linger',s,re.I), path
assert (task/'environment/LICENSE').read_bytes()==(a/'upstream-repo/code/lingergrn-1.106/LICENSE').read_bytes()
files=sorted(path for path in (task/'environment').rglob('*') if path.is_file())+[task/'instruction.md',task/'task.toml']
report="""# Public handoff · Round 2

The public contract specifies six causal commitments per stream. Each returning context can change its regulatory program. The outlet and delayed upstream records use the programs present when material entered the assay. The two-triplet delay crosses release boundaries. The worker scores each release before exposing the next packet. The two submission modules expose the complete interface. No helper program, training data, external weights or network access are required.

All public files are listed below, relative to the task directory. CPU execution, no compose override. Harbor 0.28.0 loaded the task configuration. The only public fixture is the interface smoke check.

Reviewed every task file, including tests and solution, and ran the string scan in audit.py. Zero prohibited paper, venue, author, URL, personal, host, group, shared-path or mirror identifiers. The project-only copyright holder appears solely in the verbatim required MIT notice. No archives, symlinks or embedded metadata. The contract lists all five pooled and twenty regime-specific limits. The smoke check exercises shapes and finiteness only.

## SHA-256

```text
"""
for path in files:
    report+=hashlib.sha256(path.read_bytes()).hexdigest()+'  '+str(path.relative_to(task))+'\n'
(a/'PUBLIC-HANDOFF.md').write_text(report+'```\n')
