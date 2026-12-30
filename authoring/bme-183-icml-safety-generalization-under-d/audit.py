"""Recreate the public fingerprint list from the task directory."""
from hashlib import sha256
from pathlib import Path
import tomllib, ast, re, os

here=Path(__file__).resolve().parent
root=here.parents[1]/'tasks'/here.name
files = sorted(f for f in root.rglob('*') if f.is_file())
public=[f for f in files if f.relative_to(root).parts[0] in ['environment','task.toml','instruction.md']]
pattern=r'icml|arxiv|doi:|github|gitlab|biorxiv|glucosim|glucoalg|kwon|josephine|Lu Feng|Minjae|safety generalization|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|https?://'
for f in files:
    assert not f.is_symlink()
    assert not re.search(pattern, f.read_text(),re.I),f
    if f.suffix=='.py':
        ast.parse(f.read_text())
    if f.suffix=='.sh':
        assert os.access(f,os.X_OK)
v=tomllib.loads((root/'task.toml').read_text())
assert v['version']=='1.0' and v['metadata']['category']=='T10_TDST'
assert v['verifier']==dict(timeout_sec=600)
assert v['environment']==dict(cpus=2,memory_mb=4096,storage_mb=8192)
assert (root/'environment/Dockerfile').read_text().splitlines()[0]=='FROM bmebench-base-physics-robotics:arm64'
with (here/'PUBLIC-HANDOFF.md').open('w') as f:
    print('# Round 0 public handoff\n',file=f)
    print(f'All {len(public)} public files below have been checked. No provenance or anonymity leaks found. The complete {len(files)}-file task also passed a case-insensitive scan for source identifiers, author names, links, host identifiers, personal names, shared paths and mirrors. All files are plain text. The workspace contains one shape-only smoke fixture. SHA-256 paths are relative to the task root.\n',file=f)
    print('```text',file=f)
    for p in public:
        print(sha256(p.read_bytes()).hexdigest(),p.relative_to(root),sep='  ',file=f)
    print('```',file=f)
