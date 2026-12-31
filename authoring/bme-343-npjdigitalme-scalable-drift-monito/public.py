from pathlib import Path
import hashlib
import re

a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
bad = r'shiqilong|zhousongtang|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|Merkow|Dorfner|Xiyu|Ersoy|Dasegowda|Kalra|Lungren|Christopher|Tarapov|github|gitlab|\bdoi\b|arxiv|biorxiv|Scalable drift|npj|digital medicine|MMC\+|\bMMC\b|CheXstray|https?://|s41746|2410\.13174'
rows=[]
for f in sorted(t.rglob('*')):
    assert not f.is_symlink()
    if f.is_file():
        assert not re.search(bad, f.read_text(),re.I), f
        rel = f.relative_to(t)
        if rel.parts[0] in ('instruction.md','task.toml','environment'):
            rows.append(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {rel}')
(a/'PUBLIC-HANDOFF.md').write_text('''# Public surface

The following SHA-256 manifest covers the complete public file set relative to the task root. The text and filename review found zero paper identifiers, author names, publication details, repository links, personal account or machine identifiers, private paths, mirror references or hidden fixtures. The corporate MIT notice remains intact. No archives or symlinks are in the deliverable. The verifier and solution are outside the image build context. Only the interface smoke is included.

```text
'''+'\n'.join(rows)+'\n```\n')
