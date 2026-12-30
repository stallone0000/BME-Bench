import json,sys
for v in sys.argv[1:]:
 r=json.loads(open('runs/'+v+'.log').read().splitlines()[-1])
 print(v,r['counts'])
 for c in r['cases']:
  if c['name']=='pool' or not c['pass']: print(c)
