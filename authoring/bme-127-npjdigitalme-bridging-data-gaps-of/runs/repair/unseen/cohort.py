import numpy as np
import torch

def make(i):
    r = np.random.default_rng(645375091+997*i)
    k = 16 if i%2==0 else 15
    m,w = (64,32) if i<6 else (27,2)
    E = r.normal(size=(m,w))
    target = m-3
    E[0]=E[1]=E[target]
    E[2]=-E[target]
    if i==11:
        E *= 1e-68
    ids = sorted((j for j in range(m) if j!=target),
                 key=lambda j:-float(E[j]@E[target])/np.linalg.norm(E[j]))[:k]
    records=[]
    h=np.arange(24.)
    for j in range(1,k+1):
        n=int(r.integers(33,49))
        if j==1: n=48
        deaths=int(r.integers(np.ceil(n*.15),np.floor(n*.23)+1))
        if j==2: n,deaths=40,6
        bias=r.normal(0,.28,6)
        for l in range(n):
            y=int(l<deaths)
            z=r.normal(.55*y,.85)
            age=np.clip(.32*z+r.normal(),-2,1.8)
            demo=[age,r.integers(2),r.integers(2)]
            wave=z+.35*np.sin(h/5+r.uniform(-3,3))+.18*r.normal()*h/24
            x=bias+wave[:,None]*[.52,-.44,-.33,.49,.23,.32]
            x+=r.normal(0,.32,6)+r.normal(0,.14,(24,6))
            u=r.uniform(.25,1.6)
            pulse=u*np.exp(-((h-r.integers(7,22))/4)**2)
            f=i%6
            if f==0:
                x+=pulse[:,None]*[.7,-1,0,.4,0,.15]
            elif f==1:
                x[:,2]-=1.45*pulse
                x[:,3]+=.75*pulse
            elif f==2:
                x[:,5]+=u*(h/18)**2
            elif f==3:
                x[:,4]+=pulse
                x[:,0]+=.6*pulse
            elif f==4:
                x[:,1]+=r.normal()*(h/24)**2
                x[r.integers(1,23),0]+=r.choice([-3,3])
            else:
                s=r.integers(1,15)
                x[s:s+8,1:5]=x[s-1,1:5]
                x[:6,5]=0
            x=np.clip(x,[-3,-3,-5,-3,-3,-1.45],[5,4,1.25,6,4,7])
            records.append((demo,x,y,j))
    r.shuffle(records)
    data=tuple(torch.tensor(np.asarray(col),dtype=torch.long if a==3 else torch.double)
               for a,col in enumerate(zip(*records)))
    return (E,target,k),ids,data
