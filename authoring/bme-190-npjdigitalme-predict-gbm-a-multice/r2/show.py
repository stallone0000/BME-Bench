import sys,json
from pathlib import Path
for name in sys.argv[1:]:
 r=json.loads((Path(__file__).resolve().parent/name/'results.json').read_text())
 print(name,r.get('summary'),r['counts'])
 if 'aggregates' not in r:print(r['cases'][0]);continue
 for k,v in r['aggregates'].items():
    print(k, *(f'{x:.7f}' if x is not None else '-' for x in v['means'].values()))
 c=[x for x in r['cases'] if x['details'].get('safeguards')]
 if c:
    for k in c[0]['details']['safeguards']:
        v=[(x['details']['safeguards'][k],x['name']) for x in c]
        print(k,(min if 'min' in k else max)(v))
    for k in ['displacement_mm','recurrence_transport','target_displacement_mm']:
        print(k,sorted([(round(x['details']['metrics'][k],4),x['name']) for x in c])[-5:])
 print('other errors',[(x['name'],x['details'].get('errors')) for x in r['cases'] if not x['passed'] and 'ceiling' not in x['name']][:4])
