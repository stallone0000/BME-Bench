from pathlib import Path
import re, hashlib, json, zipfile, tomllib
a = Path(__file__).parent.resolve()
root = a.parents[1]/'tasks'/a.name
bad = re.compile(rb'squidiff|nature methods|predicting cellular development|siyu he|azizilab|tavakol|yuefei|bioarxiv|biorxiv|arxiv|doi\b|10\.1038|10\.1101|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|https?://', re.I)
lines = []
for p in sorted(root.rglob('*')):
    assert not p.is_symlink()
    if p.is_dir(): continue
    name = str(p.relative_to(root))
    assert '__pycache__' not in name
    data = p.read_bytes()
    assert not bad.search(name.encode()+b'\n'+data),name
    if p.suffix == '.npz':
        with zipfile.ZipFile(p) as z:
            assert not z.testzip()
            for k in z.namelist():
                assert not bad.search(k.encode()+b'\n'+z.read(k))
    if name.startswith('environment/') or name in ('instruction.md','task.toml'):
        lines.append(f'{hashlib.sha256(data).hexdigest()}  {name}')
    if p.suffix=='.py': compile(data,name,'exec')
assert tomllib.loads((root/'task.toml').read_text())['environment']['gpus']==0
(a/'PUBLIC-HANDOFF.md').write_text('''# Blind handoff

The manifest is relative to the task root. The blind surface consists of these files only. The entire task tree, including the solution, verifier, and all weight archive members, passed the identity and source audit. No paper, author, publication, repository link, personal or host identifier, shared path or mirror was found. Keep private records, including attribution, separate from the blind surface.

## SHA-256

```
'''+ '\n'.join(lines)+'\n```\n')
print(len(lines),'public files checked')
