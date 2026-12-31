from pathlib import Path
import json,sys
for folder in sys.argv[1:]:
 p=Path('runs-r1')/folder/'results.json'
 if not p.exists():
  print(folder,'pending')
  continue
 r=json.loads(p.read_text())
 print(folder,r['counts'],r['reward'],r['elapsed_sec'],r['max_rss_mib'])
 for k,v in r['regime_means'].items():print(k,' '.join('%9.6f'%x for x in v))
 print([c['detail'] for c in r['checks'] if c['family']=='physical' or not c['pass'] and not c['family'].startswith('regime')])
