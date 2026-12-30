import json,sys
for name in sys.argv[1:]:
 z=json.load(open('r3/'+name+'/results.json'))
 print(name,z['counts'])
 for r in z['cases'][:16]:
    if 'scores' not in r or not r['passed']:print(r)
 margins=[100*(1-r['value']/r['limit']) for r in z['families'].values() if r['value'] is not None]
 for i in range(0,len(margins),6):print(*['%.2f'%m for m in margins[i:i+6]])
