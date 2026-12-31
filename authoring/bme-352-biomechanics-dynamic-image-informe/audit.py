from pathlib import Path
import re,ast,hashlib,tomllib
a=Path(__file__).resolve().parent
t=a.parent.parent/'tasks'/a.name
files=sorted(p for p in t.rglob('*') if p.is_file())
for f in files:
    data=f.read_text()
    assert not f.is_symlink()
    assert not re.search(r"noman|hormuth|faghihi|singh|github|gitlab|https?://|arxiv|doi\b|shiqilong|hongyisen|zhousongtang|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|biomechanics and modeling|dynamic image-informed|10\.1007|2607\.04551|buffalo|w05|recursiveglioma|bioRxiv",data,re.I),f
    if f.suffix=='.py': ast.parse(data)
    if f.suffix=='.toml': assert tomllib.loads(data)['environment']=={'cpus':2,'memory_mb':4096,'storage_mb':8192}
assert len(files)==15
public=[p for p in files if p.parent==t or p.parent.name=='environment']
def methods(f):
    m=ast.parse(f.read_text())
    return {n.name:ast.dump(n) for n in ast.walk(m) if isinstance(n,ast.FunctionDef)}
for file,names in [('mech_hyper.py','strain_energy first_piola_from_energy first_piola_3x3 cauchy_from_P von_mises_from_cauchy'),('td_mechHyp.py','_find_idx view')]:
    old=methods(a/'upstream-repo/BayesianInference'/file)
    new=methods(t/'environment'/file)
    for name in names.split():
        assert old[name]==new[name],name
        print('AST unchanged',name)
with (a/'PUBLIC-HANDOFF.md').open('w') as out:
    print('# Public handoff\n\nThe public surface consists of these seven regular files. SHA-256 entries are relative to the task root. Inspection and a case-insensitive scan across all 15 task files found no paper identification, repository links, host identifiers, private paths, mirror URLs or attribution leaks. No archives, bundled data or symlinks are present. The single smoke case checks only the interface. The task uses the authorized CPU image.\n\n```text',file=out)
    for p in public: print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(t),sep='  ',file=out)
    print('```',file=out)
