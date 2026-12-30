import json,sys
for file in sys.argv[1:]:
 x=json.load(open(file+'/results.json'))
 print(file,x['counts'],round(x['seconds'],2))
 for r in x['cases']:
    print('%10s'%r['id'],*(('%8.4f'%(v*1000)) for v in r.get('metrics',{}).values()),' '.join(r.get('failures',[])) if 'metrics' not in r else '')
