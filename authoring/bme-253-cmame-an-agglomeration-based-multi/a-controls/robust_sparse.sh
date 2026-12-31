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
from scipy.sparse.linalg import splu
import sheet
from threadpoolctl import threadpool_limits
_blas = threadpool_limits(limits=1, user_api="blas")

class Model:
    def __init__(self,n,dt,rx,ry,blur,noise,sites,u,w,frames):
        self.n=n
        self.k=sites
        self.s=noise
        self.u,self.w,self.dt=u,w,dt
        self.m,a=sheet.operators(n,rx,ry)
        self.lu=splu(a.tocsc())
        self.h=sheet.camera(n,blur)
        y,x=np.indices((n,n)).reshape(2,-1)
        self.xy=np.stack([x,y],axis=1).astype(float)
        self.plane=np.column_stack([np.ones(n*n),(self.xy-(n-1)/2)/(n/2)])
        self.mask=np.isfinite(frames)
        self.obs=np.nan_to_num(frames)
        self.zero=self.predict(np.zeros_like(frames[0]))
        response=np.repeat(np.eye(n*n),4,axis=0)
        kernels=[]
        for i in range(3):
            response=self.lu.solve(self.m@response)
            kernels.append(self.h@response.reshape(n*n,4,-1).mean(1))
        self.H=np.vstack(kernels)
        self.data=(self.obs-self.zero).reshape(3*n*n,-1)
        self.good=self.mask.reshape(self.data.shape)
        self.D=np.kron(np.eye(3),self.plane)
        self.proj=np.linalg.pinv(self.D)
    def predict(self,q):
        u,w=self.u,self.w
        frames=[]
        for i in range(3):
            w,ion=sheet.reaction(u,w,self.dt)
            load=u-self.dt*100*ion
            if i==0:load+=np.repeat(q,4,axis=0)
            u=self.lu.solve(self.m@load)
            frames.append(self.h@u.reshape(q.shape[0],4,-1).mean(1))
        return np.stack(frames)

    def correct(self,q):
        return self.data+self.H@q-(self.predict(q)-self.zero).reshape(self.data.shape)

    def sparse(self,steps):
        # Accelerated constrained reconstruction with sparse and curvature penalties.
        h=self.H
        q=np.zeros_like(self.obs[0])
        d=np.zeros((9,q.shape[1]))
        target=self.data
        L=np.diff(np.eye(self.n),2,axis=0)
        Q=np.kron(np.eye(self.n),L.T@L)+np.kron(L.T@L,np.eye(self.n))
        for outer in range(len(steps)):
            if outer: target=self.correct(q)
            p,b=q,d
            for i in range(steps[outer]):
                e=(target-h@p-self.D@b)*self.good
                c=self.s*(1.6+6*np.exp(-i/7))
                e=np.clip(e,-c,c)
                lam=self.s*.39
                new=np.clip(p+.295*(h.T@e-lam-.003*(Q@p)),0,.8)
                drift=b+.64*(self.proj@e)
                theta=i/(i+3)
                p,b=new+theta*(new-q),drift+theta*(drift-d)
                q,d=new,drift
        return q,d
def recover(**kw):
    model=Model(**kw)
    return model.sparse([65,48,42])[0]
PYTHON
