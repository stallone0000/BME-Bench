"""Freeze input digests for the matrix. Output artifacts are excluded."""
from verify_evidence import *
files=list(task.rglob('*'))+list(here.glob('*/apply.sh'))+[here/'run.sh',here/'matrix.sh']
paths=sorted(p for p in files if p.is_file())
manifest=here/'inputs.sha256'
directory=task.parents[1]
value=''.join(f'{sha(p)}  {p.relative_to(directory)}\n' for p in paths)
if manifest.exists():
    assert value==manifest.read_text(), 'Matrix inputs changed'
else:
    manifest.write_text(value)
print('Matrix input hashes checked:',len(paths))
