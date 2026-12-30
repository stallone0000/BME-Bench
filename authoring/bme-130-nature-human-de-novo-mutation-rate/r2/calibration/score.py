import numpy as np
limits=np.array([
    [0.1153, 0.07235, 0.1057, 0.07419, 0.02414, 0.01027],
    [0.1498, 0.08569, 0.1012, 0.07145, 0.02399, 0.009964],
    [0.1394, 0.08729, 0.1155, 0.08201, 0.02541, 0.01315],
    [0.161, 0.09088, 0.1266, 0.08966, 0.02649, 0.01374],
    [0.1423, 0.08431, 0.1122, 0.0793, 0.02503, 0.01178]])
axes='inheritance change event call rate recurrence'.split()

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
    inh=((joint-np.eye(4)[2*y[:-1]+y[1:]])**2).sum()
    cross=((d-(y[:-1]!=y[1:]))**2).sum()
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
    return np.array([inh,cross,event,count,rate,shared,d.size,v.sum()])

def metrics(x):
    out=x[:6]/x[[6,6,7,7,7,7]]
    out[[0,1,4]]=np.sqrt(out[[0,1,4]])
    return out
