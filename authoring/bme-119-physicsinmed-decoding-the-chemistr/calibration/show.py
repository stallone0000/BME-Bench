import json,sys
for f in sys.argv[1:]:
 z=json.load(open(f))['cases']
 if not z[-1].get('scores'):continue
 print(f)
 for c in z:
  print(c['name'],*(round(v*1e6,2) for v in c['scores'].values()))
 print('max',*(round(max(c['scores'][k] for c in z)*1e6,2) for k in z[-1]['scores']))
