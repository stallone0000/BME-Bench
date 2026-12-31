"""Record individual evidence files and the exact submitted control sources."""
from pathlib import Path
import hashlib,json
a=Path(__file__).resolve().parent
l=a/'logs/r2'
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
paths=[l/'cleanup.log',a/'run-r2.sh',a/'a-controls/physics_r2.py',l/'dev-physics/log',l/'calibration.log',l/'build.log',l/'frozen.sha256',a/'PUBLIC-HANDOFF.md']
for c in controls:
    paths.extend((a/'a-controls'/c).rglob('*'))
for name in ['dev-oracle','dev-repeat-oracle','fresh-oracle','fresh-repeat-oracle']+['dev-'+c for c in controls]:
    paths.extend(l/name/f for f in ('log','results.json','reward.txt'))
paths.extend((a/'fresh-r2').rglob('*'))
assert all(p.exists() for p in paths)
out=l/'evidence.sha256'
out.write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(a))+'\n' for f in sorted(paths) if f.is_file()))
