import json,sys,collections
from pathlib import Path
for n in sys.argv[1:]:
 p=Path(n)/'results.json'
 if not p.exists():continue
 d=json.loads(p.read_text())
 ds=d['summary']['diagnostics']
 print(n,len(ds),d['counts'],d['reward'],'elapsed',round(d['elapsed_sec'],3))
 print('address violations',collections.Counter(x['regime'][:2] for x in ds if x['address_errors']))
 print('conservation failures',collections.Counter(x['regime'][:2] for x in ds if max(x['conservation'].values())>1.e-6))
 print('conservation failures by epoch',collections.Counter(x['epoch'] for x in ds if max(x['conservation'].values())>1.e-6))
 print('locks',collections.Counter(x['locked'] for x in ds))
 print('passes', {k:v['pass'] for k,v in d['families'].items()})
