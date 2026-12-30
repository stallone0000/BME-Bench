import numpy as np

SCOPES=['Tracts','Phase','Recurrence','Validation','Pooled']
METRICS=['Inheritance','Change','Event','Call error','Rate','Recurrence']
LIMITS=np.array([
[.1585,.1014,.1043,.07298,.02376,.114],
[.1793,.1074,.09999,.07075,.02356,.1129],
[.188,.1227,.1144,.0817,.02495,.125],
[.1877,.1195,.1267,.08898,.02624,.1288],
[.1783,.1128,.1114,.0786,.02465,.1204]])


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
