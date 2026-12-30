import json,sys
from pathlib import Path
for name in sys.argv[1:]:
    d=json.load(open(name))
    print(name,d['counts'],round(d['elapsed'],3), 'failed families', {k:v['fail'] for k,v in d['families'].items() if v['fail']})
    print(set(c['error'] for c in d['cases'] if 'error' in c))
    for i in range(12):
        values=d['cases'][1+7*i:8+7*i]
        print('%2d'%i,*['%.8g'%c.get('ratio',c.get('value',-1)) for c in values])
    if len(d['cases'])==91 and all(c.get('value') for c in d['cases'][-6:]):
        for c in d['cases'][-6:]:
            rows=[v for v in d['cases'] if v['name'].startswith(c['name']+'-')]
            worst=max(rows,key=lambda x:x['value'])
            print('%12s %9.7g %6.2f%% %9.7g %6.2f%% %s'%(c['name'],c['value'],100-100*c['value']/c['limit'],worst['value'],100-100*worst['value']/worst['limit'],worst['name']))
