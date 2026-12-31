import json,sys,pathlib
for p in sys.argv[1:]:
 d=json.load(open(pathlib.Path(p)/'results.json'))
 print(p,d['reward'],d['counts'],d.get('runtime'))
 for g,v in d.get('metrics',{}).items():
  print(f'{g:9}', *[f"{m['value']:.5f}" for m in v.values()], '   ',*[f"{m['headroom_pct']:.1f}" for m in v.values()])
 if not d.get('metrics'): print([i['detail'] for i in d['cases'] if not i['passed']][:3])
