import numpy as np

SCOPES = ['Separated','Dense','Stable','Unstable','Low clone','High clone',
          'Paired','Dropout','Slow relay','Fast relay','Pooled']
METRICS=['Inheritance','Change','Event','Call error','Rate','Recurrence']
LIMITS = np.array([
    [0.10978, 0.07376, 0.05641, 0.04173, 0.01893, 0.08018],
    [0.10284, 0.06946, 0.05570, 0.04044, 0.01907, 0.07882],
    [0.10299, 0.06992, 0.05647, 0.04135, 0.01904, 0.08074],
    [0.10895, 0.07290, 0.05564, 0.04081, 0.01896, 0.07826],
    [0.10113, 0.06831, 0.05306, 0.03843, 0.01855, 0.07105],
    [0.11062, 0.07436, 0.05904, 0.04373, 0.01944, 0.08712],
    [0.10084, 0.06812, 0.04551, 0.03336, 0.01689, 0.07134],
    [0.11096, 0.07459, 0.06651, 0.04875, 0.02088, 0.08685],
    [0.10675, 0.07210, 0.05825, 0.04274, 0.01943, 0.08191],
    [0.10527, 0.07073, 0.05388, 0.03944, 0.01857, 0.07703],
    [0.10605, 0.07145, 0.05605, 0.04108, 0.01900, 0.07951],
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
