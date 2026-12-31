"""Freeze task contents and record an independent, single-use holdout seed."""
from pathlib import Path
import hashlib
import secrets
from audit import here, task

manifest = here/'frozen.sha256'
seed_path = here/'runs/repair/fresh.seed'
if seed_path.exists() or manifest.exists():
    raise SystemExit("A freeze already exists")
manifest.write_text(''.join(
    f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(task)}\n"
    for p in sorted(task.rglob('*')) if p.is_file()))
seed_path.write_text(str(secrets.randbits(64))+'\n')
print('Task frozen. Fresh seed', seed_path.read_text().strip())
