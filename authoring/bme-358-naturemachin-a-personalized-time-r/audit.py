import hashlib,zipfile,io,re,os,tomllib
from pathlib import Path
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
files=sorted(f for f in task.rglob('*') if f.is_file())
public=[f for f in files if f.parent==task or task/'environment' in f.parents]
bad=re.compile(rb"mengyun|qiao|mcgurk|shuo wang|paul m[. ]|matthews|o.regan|wenjia|nature machine intelligence|meshheart|10\.1038|42256-025|2409\.13825|arxiv|biorxiv|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|a personalized time-resolved",re.I)
for f in files:
    assert not f.is_symlink()
    data=f.read_bytes()
    assert not bad.search(data),f
    if f.suffix=='.npz':
        with zipfile.ZipFile(f) as z:
            for item in z.infolist():
                assert item.date_time==(1980,1,1,0,0,0) and not item.extra and not item.comment
                assert not bad.search(z.read(item)) and not bad.search(item.filename.encode())
    if f.suffix=='.py':
        compile(data,str(f),'exec')
assert len(public)==7 and len(files)==15
assert tomllib.loads((task/'task.toml').read_text())['environment']['gpus']==0
assert all(os.access(task/p,os.X_OK) for p in ('solution/solve.sh','tests/test.sh'))
manifest='\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task)) for p in public)
(root/'PUBLIC-HANDOFF.md').write_text("""# Public handoff

The seven public files are listed below relative to the task root. The image exposes one shape smoke check and one frozen synthetic numeric prior. No patient data, source checkout, control, private solution or evaluation fixtures are in the build context. Keep tests and solution outside the agent workspace. The distribution-level license and source record stay with the authoring material.

Inspection and a case-insensitive byte scan of all task files, including the array member names and contents, found zero provenance or anonymity leaks. The NumPy archive uses the earliest ZIP timestamp and no ownership fields, comments or extra records. No task symlinks. CPU execution uses the provided ARM64 base and no additional packages.

## SHA-256

```text
"""+manifest+"\n```\n")
print(manifest)
