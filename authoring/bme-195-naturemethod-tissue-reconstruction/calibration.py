from check_r2 import e,read
from statistics import mean
d=e.parent
samples=[]
for name in ['cal0','cal2000000','cal4000000','holdout','final/holdout','release/holdout']:
    rows=list(read(d/(name+'.log'))['meta']['regime_means'].values())
    x=mean(r['contact_loss'] for r in (rows[-2:] if len(rows)==6 else rows[-1:]))
    print(name,x)
    samples.append(x)
limit=round(mean(samples)/.805,5)
print('mean',mean(samples),'ceiling',limit)
assert limit==.03239
