import json,sys,glob
for p in sys.argv[1:]:
 if not open(p).read(): continue
 d=json.load(open(p))
 print(p,d['counts'],d['error'])
 rows=d['cases']
 for row in rows:
  if row['errors']: print(row['family'],row['variant'],row['errors'])
 for name,val in d['pooled'].items():
  v=[r['metrics'][name] for r in rows]
  print(name, '%.7g %.7g'%(val,max(v)), ' '.join('%.3g'%a for a in v))
