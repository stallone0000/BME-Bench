import json,sys
for folder in sys.argv[1:]:
 rows=json.load(open('repair/'+folder+'/results.json'))['cases']
 for r in rows: print(r['family'],*[round(v,6) for v in r.get('scores',{}).values()],r.get('failed'))
 print('max',*[round(max(r['scores'][k] for r in rows[:-1]),7) for k in rows[-1].get('scores',{})])
