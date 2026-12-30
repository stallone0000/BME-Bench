from pathlib import Path
import json,sys
for name in sys.argv[1:]:
 f=Path(name)/'results.json'
 if not f.exists():continue
 d=json.loads(f.read_text());m=d['metrics']
 print(name,d['elapsed_sec'],d['reward'])
 if 'history' in m:
  for k,v in m['per_regime'].items():
   print('%-14s'%k,' '.join('%.5f'%x for x in v.values()),'%.4g'%m['history'][k]['peak'],sum(m['history'][k]['admissions']))
  for scope in ('pooled','worst'):
   print('%-14s'%scope,' '.join('%.5f'%x for x in m[scope].values()),' '.join('%.2f'%(100*(1-x/m[scope+'_limits'][k])) for k,x in m[scope].items()))
