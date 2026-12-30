from pathlib import Path
import json
for f in sorted(Path(__file__).parent.glob("*/results.json")):
    r=json.loads(f.read_text())
    print(f.parent.name, r["counts"],r['summary'].get('total_elapsed_sec'))
    s=r['summary']
    for k,d in s.get('regimes_ppm',{}).items():print(k,*d.values())
    if s.get('pooled_ppm'):print('pooled',*s["pooled_ppm"].values())
    if s.get('periods_ppm'):print('worst',*[round(max(a[k] for d in s['periods_ppm'].values() for a in d),3) for k in s["pooled_ppm"]])
