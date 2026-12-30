from pathlib import Path
import json
a=Path(__file__).resolve().parent
for path in sorted((a/'results').glob('*/results.json')):
    d=json.loads(path.read_text())
    f=[x for x in d['cases'] if x['family'].startswith('regime_')]
    if not f or 'passed' not in f[0] or 'summary' not in d or 'col_means' not in d['summary']:continue
    print(path.parent.name,d['reward'],d['counts']['pass'],len({x['family'] for x in f if not x['passed']}),sum(not x['passed'] for x in f),d['summary']['col_means'],d['summary']['total_verify_sec'])
    if not d['reward']:print(str([x['details'].get('reason') for x in f if not x['passed']])[:210])
    else:
        vals=[v for x in f for v in x['details']['col_scores']]
        print(min(vals),max(vals))
