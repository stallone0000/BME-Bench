"""Inventory the public payload. Keep private testing separate."""
from pathlib import Path
import hashlib,re
a=Path(__file__).resolve().parent
root=a.parents[1]/'tasks'/a.name
files=sorted(p for p in root.rglob('*') if p.is_file())
assert len(files)==18 and all(not p.is_symlink() for p in root.rglob('*'))
public=[]
allfiles=[]
for p in files:
    data=p.read_text()
    assert not re.search(r'(?i)miccai|dyna3dgr|github|arxiv|doi\.org|zhousong|/data/shared|/home/|https?://|windrise|mirror|labdata|harbor-jobs',data),p
    row=hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(root))
    if p.parent in [root,root/'environment']:
        public.append(row)
    allfiles.append(row)
assert len(public)==10
(a/'runs/r2/task.sha256').write_text('\n'.join(allfiles)+'\n')
(a/'PUBLIC-HANDOFF.md').write_text('''# Round 2 public handoff

Use the current instruction and CONTRACT.md for the two-source offline CPU task. The renderer and binding remain immutable. The public smoke checks compilation and array shapes on one tiny identity case. Custom native symbols are permitted. The supplied handle must be used on each fit. All native derivatives are checked independently, including on fitted geometry.

The mechanical model includes regional delay and shape relaxation. The orientation and volume guard covers the closed cycle continuously. Preparation depends on covariance, two longitudinal pools and a variable transmit setting. Even and odd row frequencies have separate exposures, followed by gain, paired-slice leakage and plane ghosts. Accuracy uses five raw pooled means and four separate sets of five response-weighted regime ceilings. The regime score uses both exposure arrays. Compare before rounding.

The public build context and task metadata contain only text. The original MIT component notice is retained. There are no paper identifiers, research URLs, personal accounts, host paths, datasets or binaries in the build context. The following SHA-256 inventory is relative to the task root.

```text
'''+'\n'.join(public)+'\n```\n')
print('18 task and 10 public files inventoried')
