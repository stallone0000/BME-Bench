from experiment import batch
from pipeline import report
for i,b,r in [(8,22,16),(11,11,4)]:
    d,(_,truth,*rest)=batch(i,0)
    p=report(d)['parameters']
    delta=p-truth
    err=d['dt']*abs(delta[...,4]+d['lag']*delta[...,5])
    print(i+1,'witness arrival',err[b,r], 'batch MAE',err.mean(), 'above .5s', (err>.5).sum())
