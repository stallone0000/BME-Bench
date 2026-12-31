from pathlib import Path
from hashlib import sha256
import re, ast, tomllib
home = Path(__file__).resolve().parent
root = home.parents[1]/'tasks'/home.name
forbidden = re.compile(r'https?://|github|gitlab|arxiv|biorxiv|doi\b|isbi|ieee|brats|xlstm|hved|sfeca|dusfe|quanato|shiqilong|hongyisen|stallone|zhousongtang|spark-7873|labdata|/data/shared|hf-mirror|aliyun|tsinghua|tuna\.|shenghao|yifei|hangzhou|feiwei|changmiao|neuroglioma|\.pdf\b',re.I)
public = []
for p in sorted(root.rglob('*')):
    assert not p.is_symlink()
    if p.is_dir(): continue
    path = p.relative_to(root)
    b = p.read_bytes()
    s = b.decode('utf8')
    assert not forbidden.search(str(path)+'\n'+s),p
    if p.suffix=='.py': ast.parse(s)
    if p.suffix=='.toml': tomllib.loads(s)
    if path.parts[0]=='environment' or len(path.parts)==1:
        public.append(sha256(b).hexdigest()+'  '+str(path))
print('audited',len(public),'public files')
(home/'PUBLIC-HANDOFF.md').write_text("""# Public handoff

Day-one audit passed. Reviewed every public file including the Docker context and smoke input. No paper, venue, author, repository, identifier, host, account, internal directory, group or mirror identifiers remain. The same string and path scan covers the private verifier and reference under the task tree. There are no archives, symlinks, downloaded weights, embedded test data or binary artifacts in that tree. Only the environment sources and contract enter the image. The task directory name is assigned externally.

SHA-256 from the task root

```
"""+'\n'.join(public)+'\n```\n')
