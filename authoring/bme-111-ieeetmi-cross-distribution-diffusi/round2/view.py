import json,sys
for f in sys.argv[1:]:
 r=json.load(open(f+'.json'))
 print(f,r['counts'])
 rows={}
 for c in r['cases']:
    if 'value' in c:
        rows.setdefault(c['family'],[]).append(c['value'])
 for k,v in rows.items():print('%13s'%k,*['%7.3f'%(a*1000) for a in v])
 print(r['cases'][-2:])
