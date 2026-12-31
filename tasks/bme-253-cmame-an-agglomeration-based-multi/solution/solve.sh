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
        self.rx,self.ry=rx,ry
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
        self.H=np.vstack(kernels).astype(np.float32)
        self.initial=u.reshape(n*n,4,-1).mean(1).T
        self.time=np.arange(-1.,2.)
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
        camera=np.zeros((self.b,17+self.k))
        camera[:,7]=.245
        return shape,np.full((self.b,self.k),.43),camera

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

    def camera(self,state,jac,c,p):
        # Joint exposure and shadow derivatives, at the current spot locations.
        n,b=self.n,self.b
        def kernel(shift):
            v=np.arange(n)
            d=(v[None,None,None,:]-v[None,None,:,None]-shift[:,:,None,None])
            h=np.exp(-.5*(d/self.blur)**2)
            h/=h.sum(3,keepdims=True)
            return h[:,None],(h*(d-(h*d).sum(3,keepdims=True))/self.blur**2)[:,None]
        hx,dx=kernel(c[:,0,None]+self.time*c[:,5,None])
        hy,dy=kernel(c[:,1,None]+self.time*c[:,6,None])
        gain=np.exp(c[:,2:5]@self.plane.T)
        def image(values,left=hy,right=hx):
            out=left@values.reshape(b,-1,3,n,n)@right.swapaxes(-2,-1)
            return (out.reshape(b,-1,3,n*n)*gain[:,None,None]).reshape(values.shape)
        sep=self.xy[None,None]-p[:,:,None,:2]
        patch=np.repeat(np.exp(-np.sum(sep**2,axis=-1)/8),4,axis=0)
        trans=1-(patch*c[:,8:-9,None]).sum(1)
        v=state.reshape(b,3,-1)
        diff=np.concatenate([self.initial[:,None],v[:,:2]],axis=1)-v
        raw=v+c[:,7,None,None]*diff
        light=(raw*trans[:,None]).reshape(b,-1)
        pred=image(light)
        J=np.empty((b,jac.shape[1]+c.shape[1],3*n*n),dtype=np.float32)
        tail=J[:,jac.shape[1]:]
        j=jac.reshape(b,-1,3,n*n)
        j[:,:,1:]=j[:,:,1:]*(1-c[:,None,None,7,None])+j[:,:,:2]*c[:,None,None,7,None]
        j[:,:,0]*=1-c[:,None,7,None]
        j*=trans[:,None,None]
        val=hy.astype('f')@j.reshape(b,-1,3,n,n)@hx.astype('f').swapaxes(-2,-1)
        J[:,:jac.shape[1]]=(val.reshape(b,-1,3,n*n)*gain[:,None,None]).reshape(jac.shape)
        tail[:,0]=image(light,right=dx)
        tail[:,1]=image(light,left=dy)
        tail[:,2:5]=pred[:,None]*np.tile(self.plane.T,3)
        tail[:,5:7]=tail[:,:2]*np.repeat(self.time,n*n)
        tail[:,7]=image((diff*trans[:,None]).reshape(b,-1))
        tail[:,8:-9]=image((-raw[:,None]*patch[:,:,None]).reshape(b,self.k,-1))
        tail[:,-9:]=self.D.T
        return pred+c[:,-9:]@self.D.T,J

    def equations(self,G,h,p,a,c,it):
        k,m,R=self.k,p.shape[2]*self.k,self.repeat
        extra=p.shape[2]-5
        f=k+c.shape[1]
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
        mean=np.r_[np.tile([0,0,.97,.97,0]+[0]*extra,k),np.tile([.46]*k+[0]*7+[.245]+[0]*(k+9),R)]
        reg=self.s**2*np.r_[np.tile([0,0,22,22,18]+([2100,940,940,2100] if extra else []),k),np.tile([38]*k+[7,7,60,100,100,18,18,32]+[14]*k+[1900]*9,R)]
        ii=np.arange(size)
        A[:,ii,ii]+=reg+1e-5+(.12 if it<4 else .02 if it<8 else .001)*A[:,ii,ii]
        b-=reg*(params-mean)
        # Sparse optical attenuation and electrical loss occur on distinct shots.
        amp=a.reshape(count,R,k)
        dark=c[:,8:-9].reshape(count,R,k)
        row=np.arange(count)
        if it>=6:
            active=np.zeros_like(dark)
            sh=dark.reshape(count,-1).argmax(1)
            active.reshape(count,-1)[row,sh]=1
            select=(np.arange(R) != (sh//k)[:,None])
            idx=m+k+8+np.arange(k)[None,:]+np.arange(R)[:,None]*f
            weight=(1-active)*12
            A[:,idx,idx]+=weight
            b[:,idx]-=weight*dark
        if R>1:
            # Adapt the intact-shot coupling around the dominant negative excursion.
            amp=a.reshape(count,R,k)
            residual=amp-amp.mean(1,keepdims=True)
            intact=np.ones_like(amp)
            if it>=6:
                residual=np.where(select[:,:,None],residual/amp.mean(1,keepdims=True),1.)
                intact.reshape(count,-1)[np.arange(count),residual.reshape(count,-1).argmin(1)]=0
            strength=(self.s/(.082 if it<6 else .012))**2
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

    def fit(self,centers=None):
        if centers is None:
            p,a,c=self.start()
        else:
            p=np.pad(centers,((0,0),(0,0),(0,3)))
            p[:,:,2:4]=.95
            a=np.full((self.b,self.k),.43)
            c=np.zeros((self.b,17+self.k))
            c[:,7]=.245
        for it in range(18):
            if it==11:
                p=np.pad(p,((0,0),(0,0),(0,4)))
            q,j=self.density(p,a)
            state=self.predict(q)
            jac=(j.astype("f").reshape(-1,self.n**2)@self.H.T).reshape(self.b,-1,state.shape[1])
            if it>=9:
                # Project the variation of the reaction derivative within
                # each step onto cell means, retaining the full DG prediction.
                h=self.H[:self.n**2].T
                v1,v2,_=np.split(state,3,axis=1)
                def slope(v):
                    return (-100*self.dt*(19.5*(3*v*v-2.026*v+.013)+40*self.dt)).astype("f")
                j1,j2,j3=np.split(jac,3,axis=2)
                correction=j1*slope(v1)[:,None]
                j2=j2/1.2+correction@h
                j3=j3/1.43+correction@(self.H[self.n**2:2*self.n**2].T/1.2)+(j2*slope(v2)[:,None])@h
                jac=np.concatenate([j1,j2,j3],axis=2)
            pred,J=self.camera(state,jac,c,p)
            e=self.obs-pred
            scale=self.s*(3+5*np.exp(-it/2))
            W=self.good/np.maximum(1,abs(e/scale)**(1 if it<5 else 2))
            weighted=J*W[:,None].astype("f")
            G=weighted@J.transpose(0,2,1)
            h=(weighted@e[...,None])[...,0]
            dp,da,dc=self.equations(G,h,p,a,c,it)
            p=np.clip(p+np.clip(dp,-.41,.41),[-.3,-.3,.54,.54,-.68]+[-.10]*(p.shape[2]-5),
                      [self.n-.7,self.n-.7,1.9,1.9,.68]+[.10]*(p.shape[2]-5))
            a=np.clip(a+np.clip(da,-.2,.2),.06,.76)
            caps=np.array([.65,.65,.23,.17,.17,.5,.5,.48]+[.76]*self.k+[.10]*9)
            low=-caps
            low[7:-9]=0
            c=np.clip(c+dc,low,caps)
        result=self.density(p,a)[0].T.copy()
        if centers is None and self.k>1:
            # A fit may split a broad contact and miss a small remote one.
            # Look for a missing peak in aligned residuals of these bursts.
            i,j=np.triu_indices(self.k,1)
            dist=np.linalg.norm(p[:,i,:2]-p[:,j,:2],axis=2)
            ids=np.flatnonzero(dist.min(1)<2.75)
            if ids.size:
                from scipy.ndimage import gaussian_filter,shift
                n=self.n
                shots=(4*ids[:,None]+np.arange(4)).ravel()
                points=p[ids,:,:2].copy()
                for l,g in enumerate(ids):
                    pair=dist[g].argmin()
                    keep,replace=i[pair],j[pair]
                    points[l,keep]=(points[l,keep]+points[l,replace])/2
                    residual=np.zeros((n,n))
                    for b in range(4*g,4*g+4):
                        gain=np.exp(self.plane@c[b,2:5])
                        for f in range(3):
                            d=c[b,:2]+(f-1)*c[b,5:7]
                            err=(self.good[b]*e[b]).reshape(3,-1)[f]
                            residual+=shift(np.clip(err/gain,-.1,.1).reshape(n,n),
                                            d[::-1],order=1,mode='nearest')
                    signal=gaussian_filter(residual,.84).ravel()
                    others=np.delete(points[l],replace,axis=0)
                    away=np.linalg.norm(self.xy[:,None]-others,axis=2).min(1)
                    signal[away<2.7]=-np.inf
                    points[l,replace]=self.xy[np.argmax(signal)]
                images=np.where(self.good,self.obs,np.nan)[shots].T.reshape(3,n*n,-1)
                sub=Burst(n,self.dt,self.rx,self.ry,self.blur,self.s,self.k,
                          self.u[:,shots],self.w[:,shots],images)
                result[:,shots]=sub.fit(points)
        return result

def recover(**kw):
    with threadpool_limits(limits=1,user_api="blas"):
        return Burst(**kw).fit()
PYTHON
