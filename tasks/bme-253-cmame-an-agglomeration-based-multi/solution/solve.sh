#!/bin/bash
set -eu
cd /workspace
cat >/tmp/local_transfer.inc <<'CPP'
        int lo=n,bot=n,hi=0,top=0;
        for(int i : polytope) {
            lo=std::min(lo,i%n); hi=std::max(hi,i%n+1);
            bot=std::min(bot,i/n); top=std::max(top,i/n+1);
        }
        for(int i : polytope)
            for(int a=0;a<4;++a) {
                double x=double(i%n+(a&1)-lo)/(hi-lo);
                double y=double(i/n+(a>>1)-bot)/(top-bot);
                for(int b=0;b<4;++b)
                    blocks[16*i+4*a+b]=(b&1?x:1-x)*(b&2?y:1-y);
            }
CPP
sed -i '/TODO/r /tmp/local_transfer.inc' poly_utils.h
sed -i "/TODO/d" poly_utils.h
rm /tmp/local_transfer.inc
cat >estimate.py <<'PYTHON'
import numpy as np
import sheet
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

class Burst:
    repeat=4
    def __init__(self,n,dt,rx,ry,blur,noise,sites,u,w,frames):
        self.n=n
        self.b=frames.shape[2]
        self.k=sites
        self.u,self.w,self.dt=u,w,dt
        self.s,self.blur=noise,blur
        self.M,A=sheet.operators(n,rx,ry)
        self.lu=splu(A.tocsc())
        y,x=np.indices((n,n)).reshape(2,-1)
        self.xy=np.column_stack([x,y]).astype(float)
        self.plane=np.column_stack([np.ones(n*n),(self.xy-(n-1)/2)/(n/2)])
        self.D=np.kron(np.eye(3),self.plane)
        self.good=np.isfinite(frames).reshape(-1,self.b).T.copy()
        self.obs=np.nan_to_num(frames).reshape(-1,self.b).T.copy()
        # Approximate sensitivities for the initial dose search and scoring steps.
        h=np.repeat(np.eye(n*n),4,axis=0)
        kernels=[]
        for gain in [1.,1.20,1.43]:
            h=self.lu.solve(self.M@h)
            kernels.append(gain*h.reshape(n*n,4,-1).mean(1))
        self.H=np.vstack(kernels)
        self.base=self.predict(np.zeros((self.b,n*n)))

    def predict(self,q):
        u,w=self.u,self.w
        frames=[]
        for i in range(3):
            w,ion=sheet.reaction(u,w,self.dt)
            v=u-100*self.dt*ion
            if not i:
                v+=np.repeat(q.T,4,axis=0)
            u=self.lu.solve(self.M@v)
            frames.append(u.reshape(self.n**2,4,-1).mean(1).T)
        return np.hstack(frames)

    def start(self):
        n=self.n
        h=sheet.camera(n,self.blur)
        K=(h@self.H.reshape(3,n*n,-1)).reshape(-1,n*n)
        data=self.obs-(self.base.reshape(-1,n*n)@h.T).reshape(self.obs.shape)
        q=np.zeros((self.b,n*n))
        d=np.zeros((self.b,9))
        proj=np.linalg.pinv(self.D).T
        p,z=q,d
        for i in range(45):
            e=(data-p@K.T-z@self.D.T)*self.good
            c=self.s*(2+9*np.exp(-i/6))
            e=np.clip(e,-c,c)
            new=np.clip(p+.18*(e@K-.004),0,.8)
            offset=z+.60*(e@proj)
            beta=i/(i+3)
            p,z=new+beta*(new-q),offset+beta*(offset-d)
            q,d=new,offset
        rem=q.reshape(-1,self.repeat,n*n).mean(1)
        points=[]
        for j in range(self.k):
            center=self.xy[rem.argmax(axis=1)]
            rr=((self.xy-center[:,None])**2).sum(-1)
            weight=rem*np.exp(-.35*rr)
            center=weight@self.xy/np.maximum(1e-10,weight.sum(-1,keepdims=True))
            points.append(np.column_stack([center,np.tile([.97,.97,0],(len(rem),1))]))
            rem[rr<9]=0
        shape=np.stack(points,axis=1)
        return shape,np.full((self.b,self.k),.43),np.zeros((self.b,14))

    def density(self,p,a):
        x,y,r,s,t=np.moveaxis(p[:,:,:5,None],2,0)
        v=(self.xy[:,0]-x)/r
        z=(self.xy[:,1]-y)/s
        u=(v-t*z)/(1-t*t)
        w=(z-t*v)/(1-t*t)
        g=np.exp(-.5*(v*u+z*w))
        # Local third-order modes capture asymmetric shoulders, without
        # assuming the direction of skew is the same for every contact.
        grad=g[:,:,None,:]*np.stack([u/r,w/s,u*v/r,w*z/s,u*w],axis=2)
        if p.shape[2]>5:
            d=(z-t*v)/np.sqrt(1-t*t)
            modes=np.stack([v**3-2*v,(v*v-.7)*d,(d*d-.7)*v,d**3-2*d],axis=2)
            extra=g[:,:,None,:]*modes
            g=np.maximum(0,g+(extra*p[:,:,5:,None]).sum(axis=2))
            grad=np.concatenate([grad,extra],axis=2)
        f=np.repeat(g,self.repeat,axis=0)
        q=(a[...,None]*f).sum(1)
        jac=(np.repeat(grad,self.repeat,axis=0)*a[:,:,None,None]).reshape(self.b,-1,self.n**2)
        return np.minimum(.8,q),np.concatenate([jac,f],axis=1)*(q<.8)[:,None,:]

    def camera(self,state,jac,c):
        n=self.n
        def kernel(shift):
            v=np.arange(n)
            d=(v[None,None,:]-v[None,:,None]-shift[:,None,None])
            h=np.exp(-.5*(d/self.blur)**2)
            h/=h.sum(2,keepdims=True)
            return h[:,None],(h*(d-(h*d).sum(2,keepdims=True))/self.blur**2)[:,None]
        hx,dx=kernel(c[:,0])
        hy,dy=kernel(c[:,1])
        gain=np.exp(c[:,2:5]@self.plane.T)
        def image(values,left=hy,right=hx):
            v=left@values.reshape(self.b,-1,n,n)@right.swapaxes(2,3)
            return (v.reshape(self.b,-1,n*n)*gain[:,None]).reshape(values.shape)
        pred=image(state)
        J=np.empty((self.b,jac.shape[1]+14,state.shape[1]))
        J[:,:-14]=image(jac)
        J[:,-14]=image(state,right=dx)
        J[:,-13]=image(state,left=dy)
        J[:,-12:-9]=pred[:,None]*np.tile(self.plane.T,3)
        J[:,-9:]=self.D.T
        return pred+c[:,5:]@self.D.T,J

    def equations(self,G,h,p,a,c,it):
        k,m,R=self.k,p.shape[2]*self.k,self.repeat
        extra=p.shape[2]-5
        f=k+14
        # Scatter the shared shape blocks and the private response blocks.
        size=m+R*f
        count=len(p)
        A=np.zeros((count,size,size))
        b=np.empty((count,size))
        A[:,:m,:m]=G[:,:m,:m].reshape(count,R,m,m).sum(1)
        b[:,:m]=h[:,:m].reshape(count,R,m).sum(1)
        for r in range(R):
            j=slice(m+r*f,m+(r+1)*f)
            A[:,j,j]=G[r::R,m:,m:]
            A[:,:m,j]=G[r::R,:m,m:]
            A[:,j,:m]=G[r::R,m:,:m]
            b[:,j]=h[r::R,m:]
        # Priors on eccentricity, optical field, and frame planes.
        params=np.hstack([p.reshape(count,m),np.hstack([a,c]).reshape(count,-1)])
        mean=np.r_[np.tile([0,0,.97,.97,0]+[0]*extra,k),np.tile([.46]*k+[0]*14,R)]
        reg=self.s**2*np.r_[np.tile([0,0,22,22,18]+([2100,940,940,2100] if extra else []),k),np.tile([38]*k+[7,7,60,100,100]+[1350]*9,R)]
        ii=np.arange(size)
        A[:,ii,ii]+=reg+1e-5+(.12 if it<4 else .02 if it<8 else .001)*A[:,ii,ii]
        b-=reg*(params-mean)
        if R>1:
            # Adapt the intact-shot coupling around the dominant negative excursion.
            amp=a.reshape(count,R,k)
            residual=amp-amp.mean(1,keepdims=True)
            intact=np.ones_like(amp)
            if it>=4:
                intact.reshape(count,-1)[np.arange(count),residual.reshape(count,-1).argmin(1)]=0
            strength=(self.s/(.06 if it<4 else .012))**2
            j=np.arange(k)+m
            for i in range(R):
                for l in range(i):
                    w=strength*intact[:,i]*intact[:,l]/intact.sum(1)
                    z=j+i*f
                    y=j+l*f
                    A[:,z,z]+=w
                    A[:,y,y]+=w
                    A[:,y,z]-=w
                    A[:,z,y]-=w
                    b[:,z]-=w*(amp[:,i]-amp[:,l])
                    b[:,y]+=w*(amp[:,i]-amp[:,l])
        delta=np.linalg.solve(A,b[...,None])[...,0]
        shot=delta[:,m:].reshape(self.b,-1)
        return delta[:,:m].reshape(p.shape),shot[:,:k],shot[:,k:]

    def fit(self):
        p,a,c=self.start()
        for it in range(20):
            if it==12:
                p=np.pad(p,((0,0),(0,0),(0,4)))
            q,j=self.density(p,a)
            state=self.predict(q)
            jac=(j.reshape(-1,self.n**2)@self.H.T).reshape(self.b,-1,state.shape[1])
            if it>=10:
                # Project the variation of the reaction derivative within
                # each step onto cell means, retaining the full DG prediction.
                h=self.H[:self.n**2].T
                v1,v2,_=np.split(state,3,axis=1)
                def slope(v):
                    return -100*self.dt*(19.5*(3*v*v-2.026*v+.013)+40*self.dt)
                j1,j2,j3=np.split(jac,3,axis=2)
                correction=j1*slope(v1)[:,None]
                j2=j2/1.2+correction@h
                j3=j3/1.43+correction@(self.H[self.n**2:2*self.n**2].T/1.2)+(j2*slope(v2)[:,None])@h
                jac=np.concatenate([j1,j2,j3],axis=2)
            pred,J=self.camera(state,jac,c)
            e=self.obs-pred
            scale=self.s*(3+5*np.exp(-it/2))
            W=self.good/np.maximum(1,abs(e/scale)**(1 if it<5 else 2))
            weighted=J*W[:,None]
            G=weighted@J.transpose(0,2,1)
            h=(weighted@e[...,None])[...,0]
            dp,da,dc=self.equations(G,h,p,a,c,it)
            p=np.clip(p+np.clip(dp,-.41,.41),[-.3,-.3,.54,.54,-.68]+[-.10]*(p.shape[2]-5),
                      [self.n-.7,self.n-.7,1.9,1.9,.68]+[.10]*(p.shape[2]-5))
            a=np.clip(a+np.clip(da,-.2,.2),.06,.76)
            caps=np.array([.7,.7,.25,.20,.20]+[.10]*9)
            c=np.clip(c+dc,-caps,caps)
        return self.density(p,a)[0].T.copy()

def recover(**kw):
    with threadpool_limits(limits=1,user_api="blas"):
        return Burst(**kw).fit()
PYTHON
