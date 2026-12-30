import sys,json
from pathlib import Path
a=Path(__file__).resolve().parent
for name in sys.argv[1:]:
 d=a/'logs/r1'/name
 if not (d/'results.json').exists():print('pending',name);continue
 r=json.load((d/'results.json').open())
 print(name, r['counts'],r['reward'],int((d/'end').read_text())-int((d/'start').read_text()) if (d/'end').exists() else '-')
 for c in r['cases']:
  if 'elapsed_sec' in c or 'peak_rss_bytes' in c or (not c['passed'] and c['family'][0]!='R' and c['family']!='pooled_slas'):print(c['id'],c['detail'])
 print('                    ',' '.join('%9s'%n for n in r['metrics']['pooled']))
 for k,v in list(r['metrics']['regimes'].items())+[('pooled',r['metrics']['pooled'])]: print(k.ljust(20),' '.join('%9.6f'%x for x in v.values()))
