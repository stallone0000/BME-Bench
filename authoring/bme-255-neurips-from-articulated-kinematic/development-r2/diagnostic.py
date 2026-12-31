import action_utils as a, suite_gen as g, numpy as np
sync=a.sync_wrist
def instrument(*args):
    global lag
    lag=sync(*args)
    return lag
a.sync_wrist=instrument
for seed in (173853389,152558747698720):
    g.MASTER_SEED=seed
    rows=[]
    for i in range(144):
        c=g.generate_scored_clip(2,i)
        x=a.reconstruct(*(c[k] for k in ['pixels','enc','f','baseline','sigma']))
        delta=x-c['Q']
        m=c['meta']
        rows.append([i,lag-3-m['Lw'], *np.mean(abs(delta[:,:3]),axis=0),np.mean(abs(np.diff(delta[:,:3],axis=0))),np.mean(abs(delta[:,3:]))])
    rows=np.array(rows)
    print(seed, 'wrong',np.count_nonzero(rows[:,1]), 'mean',rows.mean(axis=0))
    print(rows[rows[:,2:4].sum(axis=1).argsort()[-10:]].round(5))
