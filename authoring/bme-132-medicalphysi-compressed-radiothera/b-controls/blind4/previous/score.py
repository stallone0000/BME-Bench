import numpy as np

limits = {
    "Kernel": (0.0163, 0.0193),
    "Fields": (0.00208, 0.0025),
    "Sensitivity": (0.00084, 0.001155),
    "Delivery": (0.00074, 0.00092),
    "Target": (0.0134, 0.0181),
    "Burden": (0.548, 0.555),
}

def measure(c,A,B,X,Z,D,E,bad):
    b,h,w=c['shape']
    r,v,pos=c['region'],c['cc'],c['xyz']
    F=c['fractions']
    u=c['rx']/F
    q=X.reshape(F,b,h,w)/u
    check=lambda ok,key: None if ok else bad.append(key)
    check(X.min()>=0 and X.max()<=c['cap'] and (X.max(1)>0).all(),'command')
    check((np.maximum(np.diff(q,axis=-1,prepend=0.),0).sum(-1)<=c['windows'][:,:,None]+1e-7).all(),'sweep')
    check(E.min()>=-1e-7,'negative')
    check((D.max(1)>0).all(),'zero dose')
    for label,path in [('full',D),('model',E)]:
        avg=path.mean(0)
        check(path.max()<=1.2800001,label+' peak')
        check((avg<=c['max_gy'][r]/c['rx']+1e-7).all(),label+' maximum')
        for i in range(2):
            mask=r==i+1
            vol=v[mask]
            check(np.average(avg[mask],weights=vol)<=c['mean_gy'][i]/c['rx']+1e-7,label+' mean'+str(i+1))
            y=path[:,mask]
            a=c['ab'][i]
            L=(y*(a+u*y)).mean(0)/(a+u)
            order=np.argsort(-L)
            cut=.1*vol.sum()
            weights=np.diff(np.minimum(np.cumsum(vol[order]),cut),prepend=0.)
            check(weights@L[order]/cut<=c['hot'][i]+1e-7,label+' hot'+str(i+1))
    target=D[:,r==0]
    avg=target.mean(0)
    check(avg.min()>=.90,'minimum')
    check((avg>=.95).mean()>=.95,'coverage')
    s,y=np.meshgrid(np.linspace(-1,1,w),np.linspace(-1,1,h))
    P=np.kron(np.eye(b),np.stack([np.ones_like(s),np.exp(-1.8*(s*s+y*y)),s,y],-1).reshape(-1,4))
    G=[]
    for i in range(4):
        weight=v*(r==i)
        G.extend([weight,*((pos-np.average(pos,axis=0,weights=weight))*weight[:,None]).T])
    G=np.array(G).T
    for bank in P,G: bank/=np.linalg.norm(bank,axis=0)
    bank=(Z.reshape(F,1,b,-1)*np.eye(b)[None,:,:,None]).reshape(F*b,-1).T/u
    err=A-B
    result={}
    for key,num,den in [('Kernel',err,A),('Fields',err@P,A@P),('Sensitivity',err.T@G,A.T@G),('Delivery',err@bank,A@bank)]:
        if np.linalg.norm(den)>0: result[key]=float(np.linalg.norm(num)/np.linalg.norm(den))
        else: bad.append(key+' denominator')
    sq=lambda x:np.mean(x*x)
    result['Target']=float(np.sqrt(sq(avg-1)+.05*target.var(1).mean()+.002*sq(target-1)))
    result['Burden']=float(np.sqrt(sum(a*sq(D[:,r==i]) for i,a in enumerate([0,.40,.32,.28]) if i)+1.2*sq(np.diff(q,axis=3))+.8*sq(np.diff(q,axis=2))))
    return result
