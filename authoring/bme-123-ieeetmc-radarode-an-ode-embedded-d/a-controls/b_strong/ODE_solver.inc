        data,H,centers=x
        load,fill=getattr(self,'state',(0.,0.))
        rows=[]
        for center in centers:
            c,a=fit(data,H[0],center-3,center+4)
            lo,hi=int(c)+37,min(int(c)+76,data.shape[1]-33)
            t,b=fit(data,H[1],lo,hi)
            clean=data
            for _ in range(2):
                residual=subtract(data,H[1],t,b)
                v,h=fit(residual,H[0],int(c)+42,min(int(c)+69,data.shape[1]-33))
                clean=subtract(data,H[0],v,h) if h[0]>.19 else data
                t,b=fit(clean,H[1],lo,hi)
            # Shared orientation from a constrained rank-one packet model.
            mat=np.stack([a,b])
            p=np.clip(mat[:,0]@mat[:,1]/max(1e-9,mat[:,0]@mat[:,0]),-1,1)
            basis=H[:,:1]+p*H[:,1:]
            c,a=fit(data,basis[0],center-3,center+4)
            t,b=fit(clean,basis[1],lo,hi)
            A=(.7*a[0]-b[0])/(.36*max(.1,.7*a[0]+b[0]))
            B=(t-c-56+5*A)/12
            s=np.clip((A-.3*load-.1*fill)/.6,-1,1)
            d=np.clip((B-.23*fill+.12*load)/.65,-1,1)
            r=c-15+5*s-2*d-4*load+3*fill
            rows.append([r,s,d])
            load=.78*load+.22*s
            fill=.61*fill+.39*d
        self.state=load,fill
        return np.array(rows)

import numpy as np

def subtract(x,H,t,a):
    y=x.copy()
    j=int(t)-32
    h=np.einsum('i,ijk->jk',a,H)
    y[:,j:j+65]-=(1-t%1)*h
    y[:,j+1:j+66]-=(t%1)*h
    return y

def fit(x,H,lo,hi):
    # Evaluate all fractional templates via adjacent-tap Gram matrices.
    windows=np.lib.stride_tricks.sliding_window_view(x[:,lo-32:hi+33],65,axis=1)
    z=np.einsum('ijk,bik->jb',windows,H)
    gram=np.einsum('ijk,ljk->il',H,H)
    cross=np.einsum('ijk,ljk->il',H[:,:,1:],H[:,:,:-1])
    f=np.arange(40)[:,None,None]/40
    normal=gram*((1-f)**2+f*f)+(cross+cross.T)*f*(1-f)
    dot=z[:-1]*(1-f)+z[1:]*f
    coef=dot@np.linalg.inv(normal)
    power=(dot*coef).sum(2)
    power[coef[:,:,0]<0]=-np.inf
    i,j=np.unravel_index(power.argmax(),power.shape)
    return lo+j+i/40,coef[i,j]
