import numpy as np

SCOPES = ['Separated','Dense','Stable','Unstable','Low clone','High clone',
          'Paired','Dropout','Slow relay','Fast relay','Pooled']
METRICS=['Inheritance','Change','Event','Call error','Rate','Recurrence']
LIMITS = np.array([
    [0.10753, 0.07233, 0.05648, 0.04185, 0.01895, 0.08013],
    [0.10286, 0.06964, 0.05556, 0.04054, 0.01917, 0.07811],
    [0.10320, 0.07024, 0.05662, 0.04159, 0.01911, 0.08015],
    [0.10679, 0.07152, 0.05543, 0.04080, 0.01902, 0.07809],
    [0.10035, 0.06804, 0.05277, 0.03834, 0.01841, 0.07023],
    [0.10935, 0.07350, 0.05928, 0.04405, 0.01970, 0.08711],
    [0.09947, 0.06698, 0.04520, 0.03326, 0.01687, 0.07128],
    [0.11025, 0.07456, 0.06677, 0.04907, 0.02102, 0.08620],
    [0.10741, 0.07286, 0.05892, 0.04349, 0.01952, 0.08241],
    [0.10260, 0.06886, 0.05316, 0.03893, 0.01861, 0.07573],
    [0.10503, 0.07089, 0.05602, 0.04119, 0.01907, 0.07912],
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
