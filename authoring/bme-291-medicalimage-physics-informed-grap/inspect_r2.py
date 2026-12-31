from pathlib import Path
import json,sys
for folder in sys.argv[1:]:
 p=Path('runs-r2')/folder/'results.json'
 if not p.exists():
  print(folder,'pending')
  continue
 r=json.loads(p.read_text())
 print(folder,r['counts'],r['reward'],r.get('runtime_sec'),r.get('peak_rss_mib'))
 for k,v in r.get('metrics',{}).items():
  if 'completed' in v: print(k,v);continue
  print(k,' '.join('%9.6f'%x['value'] for x in v.values()), ' '.join('%+6.2f'%x['headroom_pct'] for x in v.values()))
 print([c['detail'][:250] for c in r['cases'] if not c['passed'] and c['family'][0] not in 'RP'][:3])
