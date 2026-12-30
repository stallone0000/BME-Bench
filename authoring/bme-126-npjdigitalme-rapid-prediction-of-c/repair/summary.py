import sys,json
for p in sys.argv[1:]:
 c=json.load(open(p+'/results.json'))['cases']
 print(p,[(x['name'],x['errors']) for x in c if x['errors']])
 if 'metrics' in c[-1]:
  for k,x in c[-1]['metrics'].items():
   print(k,round(x,5),sorted([(round(z['metrics'][k],5),z['name']) for z in c[1:-1]],reverse=True)[:3])
