import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import convolve1d

JOINT=True

class CTReconstructor:
    def __init__(self,data):
        self.p=data
        self.d=data['encoder'].copy()
        self.b=np.zeros(data['y'].shape[-1])
        self.n=int(data['n'])
        self.f=np.zeros((2,self.n,self.n))

    def raw(self,x):
        return np.array([m@u.flatten() for m,u in zip(self.p['rays'],x)]).reshape(self.p['y'].shape)

    def blend(self,p,d):
        left,mid,right=np.lib.stride_tricks.sliding_window_view(
            np.pad(p,((0,0),(0,0),(1,1))),3,axis=2).transpose(3,0,1,2)
        return .56*mid+.22*(left+right)+.5*d[:,:,None]*(right-left)

    def A(self,x):
        return self.blend(self.raw(x),self.d)

    def AT(self,y):
        return self.back(y,self.d)

    def back(self,y,d):
        r=self.blend(y,-d)
        return np.array([m.T@u.flatten() for m,u in zip(self.p['rays'],r)]).reshape(self.f.shape)

    def blur(self,x):
        h=float(self.p['spread'])
        filt=[h,1-2*h,h]
        return convolve1d(convolve1d(x,filt,axis=2),filt,axis=1)

    def apply_data_consistency(self,x,stage):
        p=self.p
        mask=p['mask']
        sigma=p['sigma']
        s=np.median(sigma)
        weight=p['valid']*(s/sigma)**2
        scale=sigma*[10,5,3,2][stage]
        eps=[.02,.005,.001,.00025][stage]
        lam=s*[2,1.4,1,.8][stage]
        alpha=.06 if stage else 0.
        def decode(w):
            f=w[:x.size].reshape(x.shape)
            if JOINT:
                d=w[x.size:-self.b.size].reshape(self.d.shape)/5
                return f,d,w[-self.b.size:]/.55
            return f,self.d,self.b
        def loss(w):
            f,d,b=decode(w)
            z=self.blur(f)*mask
            q=self.raw(z)
            res=self.blend(q,d)+b-p['y']
            norm=np.hypot(1,res/scale)
            cost=np.sum(weight*scale**2*(norm-1))+alpha/2*np.sum((z-x)**2)
            r=weight*res/norm
            grad=self.blur(mask*(self.back(r,d)+alpha*(z-x)))
            for axis,ratio in enumerate([.75,1.,1.]):
                df=np.diff(f,axis=axis)
                tv=np.hypot(eps,df)
                cost+=ratio*lam*tv.sum()
                grad-=ratio*lam*np.diff(df/tv,axis=axis,prepend=0.,append=0.)
            if not JOINT:
                return cost,grad.ravel()
            rd=(s/.10)**2
            rb=(s/.12)**2
            cost+=.5*(rd*np.sum((d-p['encoder'])**2)+rb*np.sum(b*b))
            padded=np.pad(q,((0,0),(0,0),(1,1)))
            gd=np.sum(.5*(padded[...,2:]-padded[...,:-2])*r,axis=-1)+rd*(d-p['encoder'])
            gb=r.sum(axis=(0,1))+rb*b
            return cost,np.r_[grad.ravel(),gd.ravel()/5,gb/.55]
        start=self.f.flatten()
        bounds=[(0,2.5)]*x.size
        if JOINT:
            start=np.r_[start,5*self.d.ravel(),.55*self.b]
            bounds+=[(-2,2) if ok else (v,v) for ok,v in zip(p['valid'].any(-1).flat,(5*self.d).flat)]
            bounds+=[(-.825,.825)]*self.b.size
        sol=minimize(loss,start,method='L-BFGS-B',bounds=bounds,jac=True,
                     options=dict(maxiter=[600,750,900,1100][stage],ftol=1e-11))
        self.f,self.d,self.b=decode(sol.x)
        locked=~p['valid'].any(-1)
        self.d[locked]=p['encoder'][locked]
        return np.clip(self.blur(self.f)*mask,0,2.5),self.d,self.b,int(p['spread']>.15),.8
