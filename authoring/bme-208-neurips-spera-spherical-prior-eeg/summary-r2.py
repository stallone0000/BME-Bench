import json
from pathlib import Path
for p in sorted(Path(__file__).parent.glob("logs/r2/*/results.json")):
 if p.parent.name.split('-')[0] not in ('dev','fresh') or any(i in p.parent.name for i in ('estimate','tune')):continue
 d=json.loads(p.read_text())
 metrics={x['name']:x['metrics']['headroom_pct'] for x in d['cases'] if 'metrics' in x}
 print(p.parent.name, d['reward'],d['counts']['pass'],d['resource']['elapsed_sec'],[x['fail'] for x in d['families'].values()])
 if metrics and d['reward']:
    print(min(metrics.values()),max(metrics.values()),{k:round(v,3) for k,v in metrics.items() if not 15<=v<=24})
