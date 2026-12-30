import numpy as np

SCOPES = ['Separated','Dense','Stable','Unstable','Low clone','High clone',
          'Paired','Dropout','Slow relay','Fast relay','Pooled']
METRICS=['Inheritance','Change','Event','Call error','Rate','Recurrence']
LIMITS = np.array([
    [0.10674, 0.07136, 0.05590, 0.04137, 0.01837, 0.07991],
    [0.09823, 0.06680, 0.05453, 0.03947, 0.01874, 0.07674],
    [0.10002, 0.06823, 0.05626, 0.04092, 0.01865, 0.08033],
    [0.10412, 0.06950, 0.05419, 0.03992, 0.01847, 0.07633],
    [0.09371, 0.06338, 0.05172, 0.03758, 0.01768, 0.06962],
    [0.10990, 0.07397, 0.05871, 0.04325, 0.01940, 0.08620],
    [0.09811, 0.06593, 0.04434, 0.03250, 0.01624, 0.07091],
    [0.10593, 0.07168, 0.06599, 0.04826, 0.02060, 0.08507],
    [0.10383, 0.07052, 0.05826, 0.04287, 0.01892, 0.08087],
    [0.10034, 0.06715, 0.05219, 0.03798, 0.01820, 0.07574],
    [0.10212, 0.06888, 0.05521, 0.04041, 0.01856, 0.07834],
])


def contribution(p,y,e,o,d,q):
    v=p.valid
    assert all(np.isfinite(z).all() and z.min()>=0 and z.max()<=1 for z in (o,d,q))
    assert not d[0].any() and np.all(abs(q.sum(-1)-1)<=1e-7)
    assert np.all(q[~v]==np.eye(13)[0])
    a,b,h=o[:-1],o[1:],d[1:]
    assert np.all(h>=abs(a-b)-1e-7) and np.all(h<=1-abs(a+b-1)+1e-7)
    joint=np.stack([2-a-b-h,b-a+h,a-b+h,a+b-h],-1)/2
    focus=p.focus[:,None]==np.arange(v.shape[1])
    w=np.where(focus[:-1]|focus[1:],8,1)[:,:,None]
    pair=((joint-np.eye(4)[2*y[:-1]+y[1:]])**2).sum(-1)
    change=(h-(y[:-1]!=y[1:]))**2
    calls=np.where(q[:,:,1:].max(-1)>=.5,q[:,:,1:].argmax(-1)+1,0)
    cost=((calls!=e)*((calls>0).astype(int)+(e>0)))[v].sum()
    rate=0.
    for band in range(3):
        mask=v & (np.digitize(p.unit,[3,7])==band)[:,None]
        diff=((1-q[:,:,0]-(e!=0))*mask).sum(0)
        rate+=(diff**2/(4*mask.sum(0).clip(1))).sum()
    diff=((q[np.arange(len(e))[:,None],np.arange(e.shape[1]),p.candidate[:,None]]-(e==p.candidate[:,None]))*v).sum(1)
    return np.array([(w*pair).sum(),(w*change).sum(),((q[v]-np.eye(13)[e[v]])**2).sum(),
                     cost,rate,(diff**2/v.sum(1).clip(1)).sum(),2*w.sum(),v.sum()])


def losses(stats):
    return (stats[:6]/stats[[6,6,7,7,7,7]])**[.5,.5,1,1,.5,.5]
