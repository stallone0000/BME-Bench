from pathlib import Path
from hashlib import sha256
a=Path(__file__).parent
t=a.parents[1]/'tasks'/a.name
public=[p for p in sorted(t.rglob('*')) if p.is_file() and p.relative_to(t).parts[0] not in ['solution','tests']]
assert len(public)==16
(a/'PUBLIC-HANDOFF.md').write_text("""# Round 2 public handoff

One ARM64 CPU task in T05_CSB extends a compiled C++17 partial-order sequence graph. A family panel couples germline structural variant calls to serial specimens from one child. The public contract defines the observation process, the two method interfaces, all six losses, the pooled and group ceilings, the conservation checks and the execution budgets. All three visits are available within a block. The starter includes a single interface fixture and the graph component's license.

For independent verification use only the files below. Their SHA-256 digests are relative to the task root.

```text
"""+''.join(f'{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}\n' for p in public)+'```\n')
