import numpy as np

SCOPES = ['Separated','Dense','Stable','Unstable','Low clone','High clone',
          'Paired','Dropout','Slow relay','Fast relay','Pooled']
METRICS=['Inheritance','Change','Event','Call error','Rate','Recurrence']
LIMITS = np.array([
    [0.10479, 0.07041, 0.05637, 0.04154, 0.01882, 0.07985],
    [0.10187, 0.06904, 0.05499, 0.04003, 0.01916, 0.07745],
    [0.10158, 0.06909, 0.05646, 0.04115, 0.01903, 0.08025],
    [0.10476, 0.07028, 0.05490, 0.04042, 0.01895, 0.07706],
    [0.09617, 0.06514, 0.05183, 0.03751, 0.01817, 0.06940],
    [0.10977, 0.07395, 0.05953, 0.04407, 0.01977, 0.08695],
    [0.09890, 0.06629, 0.04483, 0.03270, 0.01710, 0.07114],
    [0.10729, 0.07290, 0.06643, 0.04880, 0.02083, 0.08547],
    [0.10557, 0.07160, 0.05830, 0.04295, 0.01947, 0.08182],
    [0.10078, 0.06772, 0.05308, 0.03864, 0.01850, 0.07539],
    [0.10321, 0.06970, 0.05567, 0.04078, 0.01899, 0.07866],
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
