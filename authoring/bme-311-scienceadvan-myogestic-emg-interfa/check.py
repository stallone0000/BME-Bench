from pathlib import Path
import hashlib, re, tomllib
folder = Path.cwd()
task = folder.parents[1]/'tasks'/folder.name
public = sorted([task/'task.toml',task/'instruction.md',*(task/'environment').rglob('*')])
pattern = re.compile(r'myogestic|s[iî]mpetru|braun|simon\b|m[aä]rz|cnejevici|oliveira|weber\b|walter\b|franke\b|h[oö]glinger|prahm|ponfick|vecchio|science adv|sciadv|github|gitlab|arxiv|biorxiv|doi\b|2408\.07817|10\.1126|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|bf8f8b31', re.I)
for path in task.rglob('*'):
    assert not path.is_symlink()
    if path.is_file():
        assert path.suffix not in ['.gz','.zip','.pyc']
        raw=path.read_text()
        match=pattern.search(raw)
        assert not match, (path,match)
        if path.suffix=='.py':
            compile(raw,str(path),'exec')
config = tomllib.loads((task/'task.toml').read_text())
assert config['environment']==dict(cpus=2,memory_mb=4096,storage_mb=8192)
assert config['verifier']==dict(timeout_sec=600.)
assert (task/'solution/solve.sh').stat().st_mode&0o111
assert (task/'tests/test.sh').stat().st_mode&0o111
assert (task/'environment/LICENSE').read_bytes()==(folder/'upstream-repo/LICENSE').read_bytes()
lines=[f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(task)}' for path in public if path.is_file()]
Path('PUBLIC-HANDOFF.md').write_text('''# Public inventory

SHA-256 over every regular file in the environment plus instruction.md and task.toml, relative to the task root. Reviewed the public text and scanned the complete task tree. Zero paper, publication, researcher, repository URL, personal account, host, shared-path or mirror disclosures detected. The standard license and its generic foundation URLs are retained. No archives, symlinks, private fixtures or solution files are in the image context.

```text
'''+ '\n'.join(lines)+'\n```\n')
print(len(lines),'public files')
