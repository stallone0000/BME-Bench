import json,glob
for p in sorted(glob.glob('logs/*.log')):
 text=open(p).read()
 if 'REPORT ' not in text: continue
 r=json.loads(text.split('REPORT ')[1].splitlines()[0])
 print(p, r['seconds'], r['reward'],r['digest'][:12],r['failed'])
 for col,t in [('mean',[.0668,.219,.26,.0064,.0359]),('worst',[.0803,.254,.326,.00815,.056])]:
  print(col, [round(x,6) for x in r[col]], [round(100*(1-x/c),2) for x,c in zip(r[col],t)])
