from pathlib import Path
import hashlib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
public=[t/'instruction.md',t/'task.toml',*sorted((t/'environment').iterdir())]
assert all(p.is_file() and not p.is_symlink() for p in public)
(a/'PUBLIC-HANDOFF.md').write_text("""# Streaming findings review, Round 2

Build the environment directory on Linux ARM64. The CPU package is self-contained and has no downloads. The required copyright and permission notice is preserved in LICENSE.

The public contract specifies the two package entry points, the information available at each commitment, delayed second reads, review capacity, quota changes and the complete scoring law. Each of six losses has a pooled ceiling and four profile ceilings. The single deterministic smoke example checks only the interface.

All public files are listed relative to the task root.

## SHA-256

```
"""+''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}\n' for p in public)+'```\n')
