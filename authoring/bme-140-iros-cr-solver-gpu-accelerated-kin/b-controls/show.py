import json,sys
d=json.load(open(sys.argv[1]))
for i,c in sorted(d['cases'].items(),key=lambda x:int(x[0])):
    m=c['metrics']; print(f"{int(i):2d} t={c['sec']:5.1f}",' '.join(f'{k}={m[k]:.3f}' for k in m), c['fail'])
lim=[.795,.67,1.13,2.95,12.85]
print('pooled',[round(x,4) for x in d['pooled']],'headroom%',[round(100*(1-x/l),1) for x,l in zip(d['pooled'],lim)])
