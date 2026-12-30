import json,pathlib,sys
for a in sys.argv[1:]:
 p=pathlib.Path(a+'/results.json')
 if p.exists():
  print(a)
  for d in json.load(open(p))['summary']['diagnostics']:
    if d['regime'].startswith('R4') and d['scan']==3:print(d['epoch'],d['locked'],d['admissions'],max(d['conservation'].values()))
