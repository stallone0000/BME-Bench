from report import *
for n in ['dev','fresh']:
 m=100*(1-means(n)/limits(n))
 print(n, m.min(),m.max(),m[-1])
 for g,vals in zip(regimes(),m):
    if min(vals)<18 or max(vals)>24: print(g,vals)
