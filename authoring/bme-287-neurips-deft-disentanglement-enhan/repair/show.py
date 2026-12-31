from pathlib import Path
import json
a=Path(__file__).resolve().parents[1]
res=a/'results/repair'
limits=json.loads((a/'repair/ceilings.json').read_text())
for fn in sorted(res.glob('*/results.json')):
 d=json.loads(fn.read_text())
 print(fn.parent.name,d['counts']['pass'],d['budgets']['total_wall_sec'],d['budgets']['combined_peak_rss_mib'])
 if d['reward'] or 'strong' in fn.parent.name:
    for scope,row in limits.items():
        print(f"{scope:8}",' '.join(f"{100*(1-d['metrics'][scope][m]/v):6.2f}" for m,v in row.items()))
