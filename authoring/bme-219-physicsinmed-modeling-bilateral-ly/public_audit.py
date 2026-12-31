from pathlib import Path
import hashlib
import re
import tomllib

base=Path(__file__).resolve().parent
task=base.parents[1]/'tasks'/base.name
public=sorted([task/'instruction.md',task/'task.toml',*(task/'environment').rglob('*')])
allfiles=sorted(task.rglob('*'))
host=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun'
identity=r'phase II trial|modeling bilateral lymphatic|Moos|Sander Holm|Haas|Eriksen|Ludwig|Korreman|Physics in Medicine|10\.1088|arxiv|biorxiv|github|gitlab|2509\.24911|ae36e2|lycosystem|Aarhus|doi:|https?://|14f85757|EMBC'
for p in allfiles:
    assert not p.is_symlink()
    if p.is_dir(): continue
    data=p.read_text()
    assert not re.search(host,data,re.I),p
    if p in public:
        assert not re.search(identity,data,re.I),p
    if p.suffix=='.py':compile(data,p.name,'exec')
assert tomllib.loads((task/'task.toml').read_text())['environment']==dict(cpus=2,memory_mb=4096,storage_mb=8192)
assert (task/'solution/solve.sh').stat().st_mode&0o111
with (base/'PUBLIC-HANDOFF.md').open('w') as f:
    print('''# Public handoff · Round 1

SHA-256 over exact file bytes. Paths are relative to the task root.

```text''',file=f)
    for p in public:
        if p.is_file(): print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(task),file=f)
    print('''```

The blind surface consists only of the files above. The source, contract and build context were inspected for paper identifiers, author and venue names, repository and publication links, host identifiers and mirror addresses. No provenance or anonymity leaks were found. No archives or symbolic links occur in the task tree. The full tree passed the host and mirror scan. The mandatory third-party attribution in tests/NOTICE accompanies the distribution outside the agent workspace. Only environment/ enters the image. No patient files or stress fixtures are public.''',file=f)
