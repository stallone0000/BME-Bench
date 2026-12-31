import hashlib, pathlib, re, tomllib, ast, subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
task=root.parent.parent/'tasks'/root.name
env=task/'environment'
public=sorted([*env.rglob('*'),task/'instruction.md',task/'task.toml'])
deny=r"zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|10\.1088|semi.?dose|zhang|Bousse|Pham|Shi,|kuangyu|julien|regfixmatch|simregmatch|physics in medicine|targeted radionuclide|https?://|2503\.05367|98a34c29|Jing |Bert\b"
for f in task.rglob('*'):
    assert not f.is_symlink()
    if f.is_dir(): continue
    txt=f.read_text()
    assert not re.search(deny,str(f.relative_to(task))+' '+txt,re.I),f
    if f.suffix=='.py': ast.parse(txt)
    if f.suffix=='.sh':
        assert f.stat().st_mode&0o111
        subprocess.run(['bash','-n',str(f)],check=True)
c=tomllib.loads((task/'task.toml').read_text())
assert c['environment']['gpus']==0 and 'environment' not in c['verifier']
tree=ast.parse((task/'tests/verifier_core.py').read_text())
tables={a.targets[0].id:ast.literal_eval(a.value) for a in tree.body if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name) and a.targets[0].id in ('EXPECTED_IMMUTABLE_SHA256','STARTER_EDITABLE_SHA256')}
assert len(tables)==2
for table in tables.values():
    for name,digest in table.items():
        assert hashlib.sha256((env/name).read_bytes()).hexdigest()==digest
assert len(public)==9
entries=[hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(task)) for f in public if f.is_file()]
(root/'PUBLIC-HANDOFF.md').write_text('''# Public handoff · Round 1

All public files are listed below relative to the task root. SHA-256 covers the shipped bytes. The task tree was inspected for identifying citations, author and repository references, source links, method identifiers, personal or host names, internal groups, absolute storage paths and mirror names. No provenance or anonymity leaks were found. No symlinks, archives, weights or patient data are shipped. The image exposes one interface-only smoke batch. The private authoring bundle retains attribution.

```text
'''+'\n'.join(entries)+'\n```\n')
