import json,sys
for file in sys.argv[1:]:
 j=json.load(open(file));c=j['cases']
 print(file,j['counts'])
 rows=[r['guards'] for r in c if 'guards' in r]
 if not rows: print(c[-1]);continue
 print([op(x[i] for x in rows) for i,op in enumerate([max,min,min,max])])
 for f in j['families']:
    vals=[round(r['value'],7) for r in c if r['family']==f and 'value' in r]
    if vals: print(f,*vals)
