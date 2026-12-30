import numpy as np

SCOPES = ['Separated','Dense','Stable','Unstable','Low clone','High clone',
          'Paired','Dropout','Slow relay','Fast relay','Pooled']
METRICS=['Inheritance','Change','Event','Call error','Rate','Recurrence']
LIMITS = np.array([
    [0.10970, 0.07320, 0.05632, 0.04162, 0.01889, 0.07996],
    [0.10502, 0.07094, 0.05611, 0.04093, 0.01890, 0.07920],
    [0.10467, 0.07091, 0.05669, 0.04156, 0.01890, 0.08063],
    [0.10959, 0.07304, 0.05574, 0.04098, 0.01889, 0.07852],
    [0.10318, 0.06923, 0.05321, 0.03864, 0.01847, 0.07104],
    [0.11094, 0.07459, 0.05921, 0.04390, 0.01932, 0.08726],
    [0.10194, 0.06882, 0.04581, 0.03397, 0.01685, 0.07180],
    [0.11214, 0.07501, 0.06654, 0.04853, 0.02073, 0.08662],
    [0.10844, 0.07287, 0.05829, 0.04283, 0.01928, 0.08130],
    [0.10587, 0.07108, 0.05416, 0.03973, 0.01851, 0.07782],
    [0.10719, 0.07200, 0.05621, 0.04127, 0.01890, 0.07958],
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
