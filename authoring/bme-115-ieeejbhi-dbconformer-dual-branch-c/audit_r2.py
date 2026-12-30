from pathlib import Path
import hashlib, json, re
a=Path.cwd()
t=a.parent.parent/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
bad=r'dbconformer|wzwvv|ieee|jbhi|arxiv|biorxiv|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|Ziwei Wang|Hongbin Wang|Tianwang Jia|Xingyi He|Siyang Li|Dongrui Wu|2506.21140|3622725|10\.1109'
def manifest(paths):
    return ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}\n' for p in sorted(paths))
files=[]
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if p.is_dir(): continue
    assert p.suffix not in ['.gz','.zip','.pyc']
    assert not re.search(bad.encode(),p.read_bytes(),re.I),p
    files.append(p)
assert not (t/'README.md').exists()
assert (t/'tests/frozen.py').read_bytes()==(t/'environment/blocks.py').read_bytes()
for f in ('alignment.py','decoder.py'):
    assert (a/'a-controls/strong_competent_baseline'/f).read_bytes()==(a/'b-controls/r1/strong'/f).read_bytes()
public=[p for p in files if p.parent in [t,t/'environment']]
(a/'results/release/task.sha256').write_text(manifest(files))
(a/'PUBLIC-HANDOFF.md').write_text("""# Public handoff

The CPU workspace contains the two starter modules, the fixed graph, its numerical calibration, a single interface smoke call, the contract and the license notice. The image inherits root. No network access or GPU is required. The task tree was checked for source attribution, paper identifiers, private names and paths, mirrors, symlinks and archives. No prohibited matches were found. The only link is the anonymous license.

Verify these SHA-256 digests from the task root.

```text
"""+manifest(public)+"```\n")
print(len(files),'files inspected,',len(public),'public digests')
