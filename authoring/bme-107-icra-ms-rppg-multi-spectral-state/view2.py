import json,sys
for n in sys.argv[1:]:
 d=json.load(open('repair2/'+n+'/results.json'))
 print(n,d['counts'])
 rows={}
 for c in d['cases']:
  if 'value' in c: rows.setdefault(c['name'].split('/')[0],[]).append(c['value'])
  elif not c['pass']:print(c)
 for k,v in rows.items():print(k,*['%.6f'%x for x in v])
 if rows:print('max',*map(max,zip(*list(rows.values())[:-1])))
