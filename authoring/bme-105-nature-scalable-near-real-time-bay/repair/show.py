import glob,json
for f in glob.glob('repair/*/results.json'):
 r=json.load(open(f))
 print(f,r['counts'],round(r.get('seconds',0),2),[''.join(c for c,x,y in zip('LMDCX',a.get('penalties',[]),a.get('limits',[])) if x>y) for a in r['cases'][1:]])
