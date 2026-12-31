import hashlib
import os
from pathlib import Path
import re
import ast
import tomllib

t=Path(os.environ['t'])
a=Path(os.environ['a'])
public=sorted(p for p in t.rglob('*') if p.is_file() and ('environment' in p.parts or p.parent==t))
ban = r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|10\.1038|s41746|2601\.10386|npj|digital medicine|handling missing modalities|ruffini|caruso|tacconi|nibid|miccolis|lovino|greco|ippolito|fiore|cortellini|zobel|perrone|vincenzi|marrocco|bria\b|ficarra|ramella|guarrasi|soda\b|naim|concatodst|CMC_utils'
for p in t.rglob('*'):
    if not p.is_file():continue
    assert not p.is_symlink()
    s=p.read_text()
    assert not re.search(ban,s,re.I),(p,re.search(ban,s,re.I))
    if p.suffix=='.py': ast.parse(s)
    if p.suffix=='.toml':tomllib.loads(s)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
header="""# Public handoff

SHA-256 over exact file bytes, relative to the task root. Anonymous CPU package. All task files are plain text. Reviewed for source identifiers, paper names, bylines, URLs identifying research sources, host and user identifiers, path and mirror leaks. No matches. The public attribution pointer identifies the license only. Keep the separate noncommercial credit record with the benchmark outside the blinded workspace. No hidden data or stress parameters are in the image.

```
"""
(a/'PUBLIC-HANDOFF.md').write_text(header+''.join(f'{sha(p)}  {p.relative_to(t)}\n' for p in public)+'```\n')
print('public hashes',len(public))
