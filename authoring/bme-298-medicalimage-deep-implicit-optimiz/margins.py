import json,sys
from pathlib import Path
for f in sys.argv[1:]:
    data=json.loads(Path(f).read_text())
    print(f,data['counts'])
    for k in data['summary']['pooled']:
        cases = [c for c in data['cases'] if c['id'].endswith('_'+k)]
        for lock in (cases[-1],max(cases[:-1],key=lambda c:c['value'])):
            print(lock['id'][:6],k,round(lock['value'],6),round(100*(1-lock['value']/lock['limit']),2))
