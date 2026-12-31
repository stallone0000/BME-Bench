import numpy as np
from scipy.fft import fft2, ifft2
from scipy.ndimage import gaussian_filter
from operators import register

Y,X=np.indices((48,48))-23.5
freq=np.fft.fftfreq(48)*48
r2=freq[:,None]**2+freq**2

def fft(z):
    return fft2(z,norm='ortho')

def back(z):
    return ifft2(z,norm='ortho').real

class Pull:
    """Bilinear sampling and its transpose."""
    def __init__(self,pose):
        a,b,u,v=pose.reshape(-1,4).T[:,:,None,None]
        x,y=X-u,Y-v
        xx=(a*x+b*y)/(a*a+b*b)+23.5
        yy=(a*y-b*x)/(a*a+b*b)+23.5
        i,j=np.floor(xx).astype(int),np.floor(yy).astype(int)
        dx,dy=xx-i,yy-j
        self.entries=[]
        for l,m,w in [(0,0,(1-dx)*(1-dy)),(1,0,dx*(1-dy)),(0,1,dy*(1-dx)),(1,1,dx*dy)]:
            ix,iy=i+l,j+m
            valid=(ix>=0)&(ix<48)&(iy>=0)&(iy<48)
            index=(ix+48*iy).clip(0,2303)+2304*(np.arange(len(xx))%10)[:,None,None]
            self.entries.append((index,w*valid))

    def __call__(self,z):
        return sum(z.ravel()[i]*w for i,w in self.entries)

    def transpose(self,q):
        return sum(np.bincount(i.ravel(),(q*w).ravel(),minlength=23040)
                   for i,w in self.entries).reshape(10,48,48)

def initial(d,v):
    x=d['anchors'][v]-23.5
    mat=np.stack([np.c_[x[:,0],-x[:,1],np.ones(3),np.zeros(3)],
                  np.c_[x[:,1],x[:,0],np.zeros(3),np.ones(3)]],axis=1)
    out=[]
    for obs,sigma in zip(d['observed'][v],d['sigma'][v]):
        A=mat.reshape(6,4)
        y=(obs-23.5).ravel()
        prior=np.diag([750,85,0,0])
        w=1/sigma
        for _ in range(4):
            at=A.T*np.repeat(w*w,2)
            p=np.linalg.solve(at@A+prior,at@y+prior[:,0])
            dist=np.linalg.norm((A@p-y).reshape(3,2),axis=1)
            w=1/np.sqrt(sigma**2+.15+.18*dist**2)
        out.extend([p]*10)
    return np.array(out)

def fit(k,mask,z,p,width,clip):
    # Shared zoom and orientation with independent respiratory offsets.
    F=Pull(p)
    gy,gx=np.gradient(z,axis=(1,2))
    fields=[z,gx,gy,(gx*X+gy*Y)/10,(gy*X-gx*Y)/10]
    pred,*deriv=fft(np.array([F(f) for f in fields]))
    residual=pred-k
    energy=np.sum(abs(pred)**2,axis=-1)
    cost=np.sum(abs(residual)**2,axis=-1)
    w=mask/(1+(cost/(.23+clip*energy))**2)
    w=w[...,None]*np.exp(-.5*r2/width**2)
    jac=np.stack(deriv,axis=1).reshape(len(k),4,-1)
    lhs=(jac.conj()*w.reshape(len(k),1,-1))
    gram=(lhs@jac.transpose(0,2,1)).real+np.eye(4)*.007
    rhs=(lhs@residual.reshape(len(k),-1,1)).real
    inv=np.linalg.inv(gram[:,:2,:2])
    cross=gram[:,2:,:2]@inv
    def pool(z):
        return z.reshape(2,10,2,-1).sum(axis=1)
    rot=np.linalg.solve(pool(gram[:,2:,2:]-cross@gram[:,:2,2:]),
                        pool(rhs[:,2:]-cross@rhs[:,:2])).repeat(10,axis=0)
    shift=inv@(rhs[:,:2]-gram[:,:2,2:]@rot)
    s,t=rot[:,:,0].T.clip(-.9,.9)/10
    x,y=shift[:,:,0].T.clip(-2.,2.)
    a,b,u,v=p.T
    damp=.88
    nxt=p+damp*np.stack([a*s-b*t,b*s+a*t,a*x-b*y,a*y+b*x],axis=1)
    angle=np.arctan2(nxt[:,1],nxt[:,0]).clip(-.29,.29)
    scale=np.linalg.norm(nxt[:,:2],axis=1).clip(.93,1.07)
    nxt[:,:2]=scale[:,None]*np.stack([np.cos(angle),np.sin(angle)],axis=1)
    nxt[:,2:]=nxt[:,2:].clip(-11,11)
    return nxt

def align(data):
    poses=[]
    for v,z in enumerate(data['prior']):
        k=data['k'][v].reshape(-1,48,48)
        mask=data['sampled'][v].reshape(-1,48)
        p=initial(data,v)
        for width,c in [(2.5,4),(3,3),(4,2),(5,1),(6,.65),(8,.4),(10,.24),(12,.17),(14,.13)]:
            p=fit(k,mask,z,p,width,c)
        # Reacquire translation when faulty phase encodes created a local minimum.
        model=fft(Pull(p)(z))
        spectrum=k*model.conj()
        power=np.sum(abs(model)**2,axis=2,keepdims=True)
        score=back(spectrum/(.38+power))
        xx,yy=np.meshgrid(freq,freq)
        shifts=p[:,2:].reshape(2,10,2)
        center=np.median(shifts,axis=1).repeat(10,axis=0)
        penalty=(xx+p[:,2,None,None]-center[:,0,None,None])**2
        penalty+=(yy+p[:,3,None,None]-center[:,1,None,None])**2
        best=(score-.00085*penalty).reshape(20,-1).argmax(axis=1)
        p[:,2]+=freq[best%48]
        p[:,3]+=freq[best//48]
        for width,c in [(7,.5),(13,.12)]:
            p=fit(k,mask,z,p,width,c)
        for _ in range(3):
            corrected=reconstruct(z,k,mask,p,z,1)
            p=refine(k,mask,z,corrected,p)
        poses.append(p)
    return np.reshape(poses,(2,2,10,4))

def refine(k,mask,z,corrected,p):
    F=Pull(p)
    pred=fft(F(corrected))
    energy=np.sum(abs(pred)**2,axis=2)
    cost=np.sum(abs(pred-k)**2,axis=2)
    w=mask/(1+(cost/(.16+.045*energy))**3)
    # Stable extracardiac structures fix the shared coordinate system.
    gy,gx=np.gradient(z,axis=(1,2))
    gate=np.clip((np.hypot(X,Y)-14.5)/1.4,0,1)
    jac=fft(np.array([F(gate*f) for f in (gx,gy,(gx*X+gy*Y)/14,(gy*X-gx*Y)/14)]))
    mat=jac.reshape(4,-1)
    lhs=(jac.conj()*w[...,None]).reshape(4,-1)
    gram=np.einsum("ij,kj->ik",lhs,mat).real
    rhs=np.einsum("ij,j->i",lhs,(pred-k).ravel()).real
    x,y,s,t=.8*np.linalg.solve(gram+.12*np.eye(4),rhs).clip(-.65,.65)
    a,b,u,v=p.T
    nxt=p+np.stack([(a*s-b*t)/14,(b*s+a*t)/14,a*x-b*y,a*y+b*x],axis=1)
    revised=fit(k,mask,corrected,nxt,14,.05)*.35+nxt*.65
    revised[:,2:]=revised[:,2:].clip(-11.9,11.9)
    return revised

def reconstruct(z,k,mask,p,seed,loops=3):
    F=Pull(p)
    K0=fft(F(z))
    y=k-K0
    signal=np.sum(abs(K0)**2,axis=2)
    gy,gx=np.gradient(z,axis=(1,2))
    mag=np.sqrt(gy*gy+gx*gx)
    confidence=np.minimum(1.,.012+4.3*mag+.6*gaussian_filter(mag,(0,1,1)))
    confidence*=np.clip((17.5-np.hypot(X,Y))/3,.04,1)
    d=.03*(seed-z)*confidence
    noise=np.median(abs(k[mask][:,16:33]))**2/.693
    for outer in range(loops):
        diff=y-fft(F(d*confidence))
        line=np.sum(abs(diff)**2,axis=2)
        ref=noise*48
        limit=(ref*2.2+.04+signal*[.14,.047,.025][outer])
        weights=(mask/(1+(line/limit)**3))[...,None]
        def adj(g):
            return F.transpose(back(weights*g))
        def h(t):
            x=t*confidence
            # Penalize variation in longitudinal change, not edges in the prior.
            return .071*t+confidence*(adj(fft(F(x)))+
                    1.1*(2*x-np.roll(x,1,0)-np.roll(x,-1,0))+
                    .19*(x-gaussian_filter(x,(0,1,1))))
        b=confidence*adj(y)
        r=b-h(d)
        q=r.copy()
        rr=np.sum(r*r)
        for _ in range(5 if loops==1 else 8):
            g=h(q)
            alpha=rr/(np.sum(q*g)+1.e-30)
            d+=alpha*q
            r-=alpha*g
            rr2=np.sum(r*r)
            q=r+(rr2/(rr+1.e-30))*q
            rr=rr2
    return (z+d*confidence).clip(0,1)

def restore(data,pose,registered):
    seed=registered.mean(1)
    result=[]
    for v,z in enumerate(data['prior']):
        k=data['k'][v].reshape(-1,48,48)
        mask=data['sampled'][v].reshape(-1,48)
        result.append(reconstruct(z,k,mask,pose[v],seed[v]))
    return np.array(result)-seed

def process(data):
    pose=align(data)
    return pose, restore(data,pose,register(data,pose))
