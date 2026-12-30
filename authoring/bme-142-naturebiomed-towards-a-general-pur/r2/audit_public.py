import hashlib, pathlib, re, ast, json
r=pathlib.Path(__file__).resolve().parent
a=r.parent
root=a.parents[1]/'tasks'/a.name
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
public=sorted(list((root/'environment').glob('**/*'))+[root/'instruction.md',root/'task.toml'])
files=sorted(x for x in root.rglob('*') if x.is_file())
assert all(not x.is_symlink() for x in root.rglob('*'))
bad=re.compile(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|github|gitlab|arxiv|neurostorm|mamba|swin|strd|s41551|2506\.11167|foundation model|nature biomedical|10\.1038|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|/home/|cheng wang|yu jiang|zhihao peng|yixuan yuan',re.I)
for f in files:
    assert not bad.search(f.read_text()), (f,bad.search(f.read_text()))
    if f.suffix=='.py': ast.parse(f.read_text())
    assert f.suffix not in ['.zip','.gz','.tar','.pyc']
doc=(root/'environment/CONTRACT.md').read_text()
v=ast.parse((root/'tests/verify.py').read_text())
for node in v.body:
    if isinstance(node,ast.Assign) and node.targets[0].id in ['POOLED_CEILINGS','REGIME_CEILINGS']:
        limits=ast.literal_eval(node.value)
        assert ' | '.join(map(str,limits.values())) in doc
def hashes(files):
    return '\n'.join(sha(x)+'  '+str(x.relative_to(root)) for x in files)+'\n'
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff, Round 2

The following SHA-256 hashes cover the complete public build context and the two public task files, relative to the task root. The build context contains the fixed packet and window code, the starter decoder, one interface smoke check, the contract, the Dockerfile and the license. It excludes reference code, verification workloads, controls and private evidence.

The task tree was checked for source identifiers, author names, publication and repository references, host and user identifiers, local paths, mirrors, symlinks and archives. No provenance or anonymity leaks were found. The original Apache license text is intact.

```text
'''+hashes(public)+'''```
''')
(r/'frozen.sha256').write_text(hashes(files))
seed=int(sha(a/'PUBLIC-HANDOFF.md')[:8],16)
(r/'unseen_seed').write_text(str(seed)+'\n')
print(len(files),'files audited, fresh seed',seed)
