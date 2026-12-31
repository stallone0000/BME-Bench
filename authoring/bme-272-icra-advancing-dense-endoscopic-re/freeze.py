from pathlib import Path
import re,hashlib
a=Path(__file__).resolve().parent
t=a.parent.parent/'tasks'/a.name
p=t/'tests/run_grader.py'
s=p.read_text()
manifest=[]
for path in [t/'instruction.md',t/'task.toml',*sorted((t/'environment').iterdir())]:
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.append(f"{h}  {path.relative_to(t)}")
    s=re.sub('"' + re.escape(path.name) + '": "[a-f0-9]{64}"',f'"{path.name}": "{h}"',s)
p.write_text(s)
(a/'frozen.sha256').write_text('\n'.join(manifest)+'\n')
