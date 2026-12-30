import json,sys
for p in sys.argv[1:]:
 try: d=json.load(open(p))
 except ValueError: continue
 print(p,round(d['seconds'],2),d['counts']['pass'],[round(row.get('E',[0])[0],5) for row in d['cases']])
 print([round(x,6) for x in d.get('rms',[])+d.get('maximum',[])])
