import json,sys
for label in sys.argv[1:]:
 d=json.load(open('r4/'+label+'.json'))
 print(label,d['counts'],d.get('rigid_floor'),d.get('worker_seconds'),d['peak_bytes'])
 for n in [120,12,6]:
  rows=[x for x in d['cases'] if x['name'].startswith(str(n)+' frames')]
  if not rows:continue
  print(n,[(round(max(x['value'] for x in rows[j::6]),6),round(100*(1-max(x['value']/x['maximum'] for x in rows[j::6])),2),sum(not x['pass'] for x in rows[j::6])) for j in range(6)])
