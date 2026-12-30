import json,sys
for path in sys.argv[1:]:
 r=json.load(open(path))
 print(path,r['counts'],r['stats'])
 scored=[x for x in r['cases'] if 'ceiling' in x]
 if not scored:
  print(r['cases'][-1]);continue
 for s in (scored[-6:],scored[:-6]):
  vals=[max(y['value'] for y in s[i::6]) for i in range(6)]
  print(' '.join('%8.6f %5.2f%%'%(v,(1-v/c['ceiling'])*100) for v,c in zip(vals,s)))
