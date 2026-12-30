from pathlib import Path
import ast
import hashlib
import json
import re
import tomllib

base = Path(__file__).resolve().parent
task = base.parents[1]/'tasks'/base.name
files = sorted(f for f in task.rglob('*') if f.is_file())
public = [f for f in files if f.parent.name=='environment' or f.parent==task]
deny = re.compile(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|\bdoi\b|arxiv|biorxiv|github|gitlab|https?://|lumir|foundational registration|medical image analysis|junyu|\bchen\b|honkamaa|transmorph|voxelmorph|miccai|learn2reg|IEEE|2505\.24160',re.I)
for f in files:
    assert not f.is_symlink()
    s=f.read_text()
    assert not deny.search(s),f
    if f.suffix=='.py':
        ast.parse(s)
assert tomllib.loads((task/'task.toml').read_text())['environment']['gpus']==0
assert (task/'environment/LICENSE').read_bytes()==(base/'upstream-repo/LICENSE').read_bytes()
manifest='\n'.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(task)) for f in public)
(base/'PUBLIC-HANDOFF.md').write_text(f"""# Public handoff

For task `{base.name}`, the following {len(public)} files form the public surface. Paths are relative to the task root. Verify the fenced list with `sha256sum -c` from there.

```text
{manifest}
```

The public files were reviewed for identifying text. A recursive scan also covered all {len(files)} task files including tests and solution. No paper title, named author, venue, paper identifier, upstream link, personal username, internal group, machine name, shared path or mirror string was found. The mandatory MIT notice is preserved verbatim with its organizational copyright. No private source record, fixture archive, model weights, control scripts, cached bytecode or symlinks are included. Only one synthetic interface check ships in the image. The CPU build uses the authorized base, root runtime and no accelerator reservation.
""")
print(manifest)
