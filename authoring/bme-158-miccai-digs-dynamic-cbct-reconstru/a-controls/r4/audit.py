"""Verify anonymous public boundary and write the blind hash manifest."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import ast,re,sys
import tomllib

a=Path(__file__).resolve().parents[2]
task=a.parents[1]/'tasks'/a.name
forbidden=re.compile(rb'(?:\bDIGS\b|yuliang|huang|imraj|thielemans|mcclelland|thomas joyce|hawkes|elekta|\bucl\b|miccai|arxiv|biorxiv|2506\.22280|doi\.org|https?://|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna\.tsinghua|modelscope|tsinghua|hf-mirror|aliyun|pypi\.tuna|575539cdb5b3)',re.I)
manifest=[]
for p in sorted(task.rglob('*')):
    assert not p.is_symlink(),p
    if not p.is_file(): continue
    name=p.relative_to(task).as_posix()
    assert p.suffix not in ('.so','.pyc','.tmp','.log','.bak')
    content=p.read_bytes()
    if p.suffix=='.py':ast.parse(content)
    if p.suffix=='.npz':
        with ZipFile(p) as z:
            content=b'\n'.join(k.encode()+z.read(k) for k in z.namelist())
            assert set(z.namelist())=={s+'.npy' for s in 'DSD DSO angles dDetector dVoxel mode nDetector nVoxel offDetector offOrigin projections timestamps soft scatter invalid retain mix gauge monitor'.split()}
    if name.startswith("environment/") or name in ("instruction.md","task.toml"):
        assert not re.search(rb"deformation.informed|4D Gaussian splatting|low.rank free.form deformation|\bsingh\b|\bjoyce\b",content,re.I),name
    matches=forbidden.findall(name.encode()+b'\n'+content)
    if matches:raise ValueError((name,matches))
    if name.startswith('environment/') or name in ('instruction.md','task.toml'):
        manifest.append(f"{sha256(p.read_bytes()).hexdigest()}  {name}")
conf=tomllib.loads((task/'task.toml').read_text())
assert conf['environment']['gpus']==1 and conf['metadata']['category']=='T02_BIIP_TECH'
assert not (task/'environment/tests').exists()
assert not (task/'environment/solution').exists()
assert len(list((task/'environment/smoke_data').iterdir()))==1
header=f"""# Round 4 public handoff

The solver receives `instruction.md`, `task.toml` and the image built from `environment/`. Read `/workspace/CONTRACT.md` for the complete measurement, interface and scoring specification. The single small scan is for schema and integration checks. It has a constant instrument and no clinical acceptance data.

The public boundary contains {len(manifest)} files. The audit covered paths, text, source, build files and every decompressed smoke member. It found no paper identifiers, author names, source URLs, local account or machine names, private paths or mirror URLs. No control, solution, verifier or hidden case data is in the build context. No new external downloads are needed at runtime.

## SHA-256 manifest

Paths are relative to the task directory.

```text
"""
(a/'PUBLIC-HANDOFF.md').write_text(header+'\n'.join(manifest)+'\n```\n')
print(len(manifest),'public hashes recorded')
