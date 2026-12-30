from pathlib import Path
import json
root=Path(__file__).parent
for label in ['dev','dev-repeat','holdout-d','holdout-d-repeat','holdout-b','holdout-c','holdout','timing']:
 p=root/label/'results.json'
 if not p.exists(): continue
 r=json.loads(p.read_text())
 h=[(float(c["detail"].split()[-1].split('%')[0]),c['id']) for c in r['cases'] if c['id'].endswith('_cap') and 'headroom' in c['detail']]
 print(label,r['counts']['pass'],r['resources']['elapsed_sec'],min(h),max(h))
