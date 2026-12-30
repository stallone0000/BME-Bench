import numpy as np
limits=np.array([
    [0.1585, 0.1014, 0.1043, 0.07298, 0.02376, 0.114],
    [0.1793, 0.1074, 0.09999, 0.07075, 0.02356, 0.1129],
    [0.188, 0.1227, 0.1144, 0.0817, 0.02495, 0.125],
    [0.1877, 0.1195, 0.1267, 0.08898, 0.02624, 0.1288],
    [0.1783, 0.1128, 0.1114, 0.0786, 0.02465, 0.1204]])
axes="inheritance change event call rate recurrence".split()

def score(raw,y,z,data):
    t,n=z.shape
    o,d,e=[x.reshape(t,n,k) for x,k in zip(np.split(data,[2*t*n,4*t*n]),[2,2,13])]
    v=raw.valid
    if not ((data>=0)&(data<=1)).all(): raise ValueError('range')
    if np.any(abs(e.sum(-1)-1)>1e-7) or np.any(e[~v]!=np.eye(13)[0]): raise ValueError('event')
    a,b=o[:-1],o[1:]
    if d[0].any(): raise ValueError('initial')
    d=d[1:]
    if (d<abs(a-b)-1e-7).any() or (d>1-abs(a+b-1)+1e-7).any(): raise ValueError('joint')
    joint=np.stack([2-a-b-d,b-a+d,a-b+d,a+b-d],-1)/2
    target=np.maximum(raw.focus[:-1],raw.focus[1:])
    weight=np.where(np.arange(n)==target[:,None],8.,1.)[...,None]
    inh=(weight*((joint-np.eye(4)[2*y[:-1]+y[1:]])**2).sum(-1)).sum()
    cross=(weight*(d-(y[:-1]!=y[1:]))**2).sum()
    event=((e[v]-np.eye(13)[z[v]])**2).sum()
    call=np.where(e[...,1:].max(-1)>=.5,e[...,1:].argmax(-1)+1,0)
    loss=((call!=z)&v)
    count=(loss&(call>0)).sum()+(loss&(z>0)).sum()
    rate=0.
    for band in (raw.unit<=2,(raw.unit>2)&(raw.unit<=6),raw.unit>6):
        use=v&band[:,None]
        diff=((1-e[...,0]-(z!=0))*use).sum(0)
        rate+=(diff**2/(4*np.maximum(use.sum(0),1))).sum()
    proposed=e[np.arange(t)[:,None],np.arange(n),raw.candidate[:,None]]
    diff=((proposed-(z==raw.candidate[:,None]))*v).sum(1)
    shared=(diff**2/np.maximum(v.sum(1),1)).sum()
    return np.array([inh,cross,event,count,rate,shared,2*weight.sum(),v.sum()])

def metrics(x):
    out=x[:6]/x[[6,6,7,7,7,7]]
    out[[0,1,4,5]]=np.sqrt(out[[0,1,4,5]])
    return out
