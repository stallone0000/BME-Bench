import json,sys
for f in sys.argv[1:]:
 print(f)
 rows=[json.loads(l) for l in open(f) if l.startswith('{')]
 for r in rows:print(r['id'],*[round(x,4) for x in r.get('losses',[])], '|',*[round(x,3) for x in r.get('ratios',[])],r.get('error',''))
 if rows and 'ratios' in rows[0]:print('avg',*[round(sum(col)/len(rows),3) for col in zip(*(r.get('ratios',[]) for r in rows))])
