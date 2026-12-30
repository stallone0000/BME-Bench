from pathlib import Path
import re, hashlib, zipfile, json, ast
from harbor.models.task.task import Task
here=Path(__file__).resolve().parent
root=here.parents[1]/'tasks'/here.name
task=Task(root)
assert task.config.environment.gpus==0
files=sorted(p for p in root.rglob('*') if p.is_file())
forbidden=re.compile(rb'sctrilemma|balancing identity|neurips|yunhak|yoonho|junseok|namkyeong|sang-yeon|yinhua|hyomin|seonghwan|jaechang|woo youn|sungsoo|chanyoung|kaist|HITS\b|github|gitlab|arxiv|biorxiv|\bdoi\b|2609\.38840|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|PB-Cond|E-Gate|C-Route|https?://',re.I)
manifest=[]
for p in files:
    rel=p.relative_to(root)
    assert not p.is_symlink() and '__pycache__' not in p.parts
    data=p.read_bytes()
    assert not forbidden.search(str(rel).encode()+data),rel
    if p.suffix=='.py':
        ast.parse(data)
    if p.suffix=='.npz':
        with zipfile.ZipFile(p) as z:
            for info in z.infolist():
                assert info.date_time==(1980,1,1,0,0,0)
                assert not forbidden.search(info.filename.encode()+z.read(info))
    if rel.parts[0] in ('instruction.md','task.toml','environment'):
        manifest.append(f'{hashlib.sha256(data).hexdigest()}  {rel}')
(here/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

SHA-256 paths are relative to the task root. This list covers all public files.
The image contains one shape check, anonymized model code, synthetic panel
calibration and synthetic fitted tensors. No paper or repository identifiers,
author or venue credits, personal or host identifiers, shared paths, internal
groups or mirror URLs were found in the task contents. This includes filenames
relative to the task, source comments, NumPy archive keys, metadata and members.
No original checkpoint, training corpus, evaluation parameters or evidence
logs enter the image. The externally assigned task directory name is outside
the image. The solution and private tests are excluded from this manifest.

```text
'''+ '\n'.join(manifest)+'\n```\n')
print(len(files),'files audited,',len(manifest),'public')
