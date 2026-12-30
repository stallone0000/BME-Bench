import numpy as np
limits=np.array([[.335,.163,.116,.082,.0235],[.374,.161,.087,.064,.0197],
 [.3,.151,.152,.106,.027],[.391,.203,.122,.091,.0235],[.346,.168,.117,.084,.0231]])
axes='inheritance crossover event call rate'.split()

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
    return np.array([inh,cross,event,count,rate,d.size,v.sum()])

def metrics(x):
    out=x[:5]/x[[5,5,6,6,6]]
    out[[0,1,4]]=np.sqrt(out[[0,1,4]])
    return out
