from verify_r2 import *
validation=['fresh1','holdout2','holdout3','holdout4']
def stats(names):
 values={}
 for n in names:
  if not (runs/n/'results.json').exists():
   print(n,'running'); continue
  d=read(n)
  vals={(r,m): v['headroom_pct'] for r,g in d['metrics'].items() for m,v in g.items()}
  print(n,d['seed'],d['runtime_sec'],d['reward'],round(min(vals.values()),3),round(max(vals.values()),3),[(k,round(v,3)) for k,v in vals.items() if v<15 or v>24])
  for k,v in vals.items():values.setdefault(k,[]).append(v)
 return {k:sum(v)/len(v) for k,v in values.items()}
if __name__=='__main__':
 stats(['dev1','dev2'])
 ag=stats(validation)
 print(min(ag.values()),max(ag.values()),{k:v for k,v in ag.items() if v<15 or v>24})
