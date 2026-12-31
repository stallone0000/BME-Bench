import json,sys
from pathlib import Path
for file in sys.argv[1:]:
 d=json.loads(Path(file).read_text())
 print(file, d['reward'],d.get('walk_runtime_sec'),d.get('output_sha256'))
 for kind in ('pooled','regime'):
    limits=d[kind+'_limits']
    vals=[d['pooled'][m] if kind=='pooled' else max(r[m] for r in d['regimes'].values()) for m in limits]
    print([round(v,4) for v in vals], [round(100*(1-v/l),2) for v,l in zip(vals,limits.values())])
