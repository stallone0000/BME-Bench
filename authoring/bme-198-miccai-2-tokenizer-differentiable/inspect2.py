import json,sys
from pathlib import Path
for name in sys.argv[1:]:
 path=Path('logs/r2')/name/'results.json'
 if not path.exists():continue
 data=json.loads(path.read_text())
 print(name,data['counts'])
 for c in data['cases']:
    if c['family'].startswith('regime') and 'metrics' in c:
        print('%-30s'%c['name'], ' '.join('%6.2f'%(v*1000) for k,v in c['metrics'].items() if k not in ['dims','elapsed_sec']), c['metrics']['elapsed_sec'])
    elif c['family']=='conservation' and not c['passed']:
        print(c['detail'][:125])
 for k in ('pooled','worst'):
    print(k,' '.join('%6.3f'%(v*1000) for v in data['summary_metrics'].get(k,{}).values()))
