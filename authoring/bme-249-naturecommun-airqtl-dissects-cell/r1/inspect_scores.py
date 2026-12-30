import sys,json
for path in sys.argv[1:]:
 r=json.load(open(path))
 print(path)
 for c in r['cases']:
  if c['family']=='regime_ceilings': print('%23s'%c['name'],*[f'{v:.6f}' for v in c['metrics'].values()])
