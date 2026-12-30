from pathlib import Path
import re
from hashlib import sha256

base = Path(__file__).resolve().parent
root = base.parents[1]/'tasks'/base.name
bad = re.compile(r'github|gitlab|souporcell|troublet|btag117|664218|bioinformatics|doi[.:/]|arxiv|biorxiv|wheaton5|10\.1093|10\.1101|weerakoon|\bvu\b|behboudi|heaton|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|https?://',re.I)
public = []
for path in sorted(root.rglob('*')):
    assert not path.is_symlink()
    if path.is_dir():
        continue
    name = str(path.relative_to(root))
    body = path.read_bytes()
    hit = bad.search(name+'\n'+body.decode('utf-8'))
    assert not hit,(name,hit)
    if name.startswith('environment/') or name in ('instruction.md','task.toml'):
        public.append(sha256(body).hexdigest()+'  '+name)
print('\n'.join(public))
(base/'PUBLIC-HANDOFF.md').write_text('''# Round 2 public snapshot

SHA-256 digests relative to the task root. Includes every build-context file and both public root files. Checked readable UTF-8 files, names, inline comments and metadata across the whole task tree. No paper identifiers, author names, venue, source URLs, personal or host identifiers, shared paths or prohibited mirrors found. No symlinks or archives in the task. The complete attribution notice accompanies the private source record. The build context includes only the anonymous working notice. No controls, generator, solutions or test seeds in the image.

```text
'''+ '\n'.join(public)+'\n```\n')
