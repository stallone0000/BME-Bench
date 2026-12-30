import numpy as np
from courses import banks

names=['Kernel','Fields','Sensitivity','Delivery','Target','Burden']
limits=np.array([[0.0247, 0.00264, 0.00077, 0.00101, 0.0168, 0.540],
                 [0.0288, 0.00336, 0.00115, 0.00137, 0.0181, 0.548]])

def assess(c,A,transfers,cal,planner,framework):
    b,h,w=c['shape']
    m,n=A.shape
    F,R=c['fractions'],c['rx']
    u=R/F
    k=c['region']
    target=k==0
    S,H,W=framework.split(A,c['threshold_perc'],c['rank'])
    data,H,W=cal((c,S,H,W,A-S.toarray()-H@W),(S.data.shape,H.shape,W.shape))
    if data.min()<0 or any(np.max(abs(v))>10000 for v in (data,H,W)):
        raise ValueError('model bounds')
    S.data=data
    E=A-S.toarray()-H@W
    P,G=banks(c)
    norm=np.linalg.norm
    err=[norm(E)/norm(A),norm(E@P)/norm(A@P),norm(E.T@G)/norm(A.T@G)]
    opt=framework.Optimization(c)
    opt.create_problem(S,H,W,[1]*6)
    paths=[[],[]]
    q=[]
    Z=np.zeros((n,F*b))
    physical = {"cap_slack":float("inf"), "sweep_slack":float("inf")}
    bad=set()
    def check(ok,label):
        if not ok: bad.add(label)
    eps=1e-7
    live=dict(c,**{key:np.zeros(m) for key in ('delivered','predicted','squares','predicted_squares')})
    for t,T in enumerate(transfers):
        live.update(step=t,transfer=T)
        x,=planner((live,S,H,W),((n,),))
        if x.min()<0 or x.max()>c['cap']:
            raise ValueError('fluence bounds')
        physical["cap_slack"]=min(physical["cap_slack"], c["cap"]-x.max())
        check(x.max()>0, "zero fluence")
        q.append((x/u).reshape(b,h,w))
        sweep=np.maximum(0,np.diff(q[-1],axis=2,prepend=0)).sum(2)
        physical["sweep_slack"]=min(physical["sweep_slack"], (c["windows"][t,:,None]-sweep).min())
        check(np.all(sweep<=c['windows'][t,:,None]+eps),'sweep')
        z=T@x
        Z[:,t*b:(t+1)*b]=np.repeat(np.eye(b),h*w,axis=0)*(z/u)[:,None]
        opt.vars['x'].value=z
        opt.vars['Wx'].value=W@z
        d,e=A@z/u,opt.dose.value/u
        if not np.isfinite([d,e]).all(): raise ValueError('invalid dose')
        check(d.max()>0, "zero dose")
        check(e.min()>=-eps,'negative prediction')
        for idx,(y,key,sq) in enumerate(((d,'delivered','squares'),(e,'predicted','predicted_squares'))):
            paths[idx].append(y)
            live[key]+=y
            live[sq]+=y*y
            check(y.max()<=1.28+eps,key+' peak')
    for key,ys in zip(('full','model'),paths):
        avg=np.mean(ys,axis=0)
        physical[key+"_peak"]=np.max(ys)
        physical[key+"_max_ratio"]=np.max(avg/(c["max_gy"][k]/R))
        check(np.all(avg<=c['max_gy'][k]/R+eps),key+' max')
        for j,a in enumerate(c['ab']):
            organ=k==j+1
            v=c['cc'][organ]
            physical[f"{key}_mean_ratio_{j+1}"]=np.average(avg[organ],weights=v)/(c["mean_gy"][j]/R)
            check(np.average(avg[organ],weights=v)<=c['mean_gy'][j]/R+eps,key+' mean')
            f=np.array(ys)[:,organ]
            L=np.mean(f*(a+u*f),0)/(a+u)
            order=np.argsort(-L)
            vol=.1*v.sum()
            parts=np.diff(np.minimum(vol,np.r_[0,v[order].cumsum()]))
            physical[f"{key}_hot_ratio_{j+1}"]=(parts@L[order]/vol)/c["hot"][j]
            check(parts@L[order]/vol<=c['hot'][j]+eps,key+' hot')
    d=np.array(paths[0])
    a=d[:,target]
    D=a.mean(0)
    physical.update(target_min=D.min(), coverage=np.mean(D>=.95))
    check(D.min()>=.90 and 100*np.count_nonzero(D>=.95)>=95*D.size,'coverage')
    C=np.mean((D-1)**2)
    V=a.var(axis=1).mean()
    J=np.mean((a-1)**2)
    M=sum(weight*np.mean(d[:,k==j]**2) for j,weight in enumerate([.4,.32,.28],1))
    smooth=sum(weight*np.mean(np.diff(q,axis=ax)**2) for ax,weight in [(-1,.6),(-2,.4)])
    denominator = norm(A@Z)
    check(denominator>0, "undefined delivery")
    delivery = norm(E@Z)/denominator if denominator else None
    return err+[delivery,np.sqrt(C+.05*V+.002*J),np.sqrt(M+2*smooth)],sorted(bad),physical
