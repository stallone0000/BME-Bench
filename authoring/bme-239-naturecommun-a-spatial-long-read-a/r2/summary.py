import json
from pathlib import Path
for p in sorted(Path().glob("*/results.json")):
    if p.parent.name not in "r1_winner dev dev2 unseen unseen2 strong_competent_baseline nop decoupled_or_static standalone_bypass".split(): continue
    d=json.loads(p.read_bytes())
    print(p.parent.name, d['reward'], d['runtime_sec'], d['counts']['pass'],d['counts']['total'],d.get('commitment_sha256','')[:12],{k[4:]:v['fail'] for k,v in d['families'].items() if k.startswith("sla_")})
