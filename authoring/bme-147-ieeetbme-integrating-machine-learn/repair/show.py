from pathlib import Path
import json,sys
sets=[]
for f in sys.argv[1:]:
 p=Path(f)/'results.json'
 if not p.exists():
  print(f,(Path(f)/'log').read_text().strip().splitlines()[-1])
  continue
 x=json.loads(p.read_text())
 print(f, x['counts'],x['runtime_sec'])
 sets.append(x)
if not sets:exit()
for k in sets[0]['pooled_metrics']:
 v=[x['pooled_metrics'][k] for x in sets]
 print(f"{k:24}",*(f'{x:.4f}' for x in v),f'  (limit {max(v)/.849:.4f} to {min(v)/.76:.4f})')
print('worst')
for k in sets[0]['worst_case_ceilings']:
 v=[x['worst_case_metrics'][k] for x in sets]
 print(f"{k:24}",*(f'{x:.4f}' for x in v),f'  (limit {max(v)/.849:.4f})')
