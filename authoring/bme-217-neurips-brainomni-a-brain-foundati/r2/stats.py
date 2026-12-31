import json,sys
for name in sys.argv[1:]:
 d=json.load(open(name))
 print(name,d.get('runtime'),d['reward'],d['counts'])
 for k,v in d['regimes'].items():
  print(k,' '.join('%8.5f'%x for x in (v['means'] or {}).values()),"slack", [round(100*(1-x/v["limits"][m]),2) for m,x in (v["means"] or {}).items()] if "limits" in v else None)
 for i in [i for i in d['cases'] if not i['passed'] and not i['family'].endswith('slas')][:2]:print(i)
