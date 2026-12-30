import json,sys
for p in sys.argv[1:]:
 if not open(p).read():continue
 d=json.load(open(p))
 print(p,d['counts'],d.get('elapsed'))
 for k,v in d['pooled'].items():
  vs=[r['metrics'][k] for r in d['cases']]
  print(k,'%.9g %.9g'%(v,max(vs)), ' '.join('%.3g'%a for a in vs))
 print([r['errors'] for r in d['cases']])
