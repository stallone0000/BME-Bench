import json,sys,pathlib
for d in sys.argv[1:]:
 r=json.loads((pathlib.Path(d)/'results.json').read_text())
 print(d,r.get('error',''))
 for c in r['cases']:
  print(c['name'], *['%.6f'%x for x in c.get('penalties',[])],c.get('error',''),*[k for k,v in c['checks'].items() if not v])
