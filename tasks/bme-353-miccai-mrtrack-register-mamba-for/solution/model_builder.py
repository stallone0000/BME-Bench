"""Sequential posterior over stroke shape, phase, probe motion and beam drift."""
import numpy as np
import cv2
from transhead import TransHead


def stroke(phi, k):
    return np.arcsin(k*np.sin(phi))/np.arcsin(k)


class ModelBuilder:
    def __init__(self, initial):
        self.head = TransHead(initial)
        self.last = initial
        self.filters = [Posterior(initial,i) for i in range(3)]

    def track(self, evidence):
        estimates = np.stack([f.track(evidence) for f in self.filters])
        # Consensus downweights isolated locks on coherent clutter.
        median = np.median(estimates,axis=0)
        disagreement = np.sum((estimates[:,:,:2]-median[:,:2])**2,axis=2)
        w = 1/(.35+disagreement)
        combined = (estimates*w[:,:,None]).sum(0)/w.sum(0)[:,None]
        self.last = limit(self.last,combined[:,:2],7.)
        return np.hstack((self.last,limit(self.last,combined[:,2:],11.)))


class Posterior:
    def __init__(self, initial, i):
        self.i = i
        self.b = b = len(initial)
        self.rng = np.random.default_rng(710+i)
        self.n = n = 1152
        self.rows = np.arange(b)[:,None]
        self.t = 0
        x,y = initial.T[:,:,None]/.35
        self.last = initial
        self.x = x
        self.y = y
        u = lambda: self.rng.random((b,n))
        self.f = .18+.46*u()
        self.k = np.clip(1.33-1.55*self.f+.45*(u()-.5),.22,.998)
        self.a = np.clip(23-16*self.f+7*(u()-.5),10,24)
        self.c = np.clip(56+20*(u()-.5),x-self.a,x+self.a)
        self.p = np.arcsin(np.clip(np.sin((x-self.c)/self.a*np.arcsin(self.k))/self.k,-1,1))
        self.p = np.where(u()<.5,self.p,np.pi-self.p)
        self.s = 3.4*(u()-.5)
        self.v = .6*(u()-.5)
        self.h = y-self.s*stroke(self.p,self.k)
        self.f0 = self.f.copy()

    def track(self, evidence):
        tip, shaft = evidence
        n,b = self.n,self.b
        if self.t:
            # Diffuse slow stroke parameters independently of local rate.
            noise = self.rng.standard_normal((8,b,n))
            self.f0 = np.clip(self.f0+.009*noise[0],.17,.655)
            self.f = np.clip(.86*self.f+.14*self.f0+.024*noise[1],.14,.78)
            self.p += self.f+.03*noise[2]
            # Retain support through reversals even after a run of false peaks.
            m = n//[20,45,13][self.i]
            self.p[:,:m] += .77*self.rng.standard_normal((b,m))
            self.f[:,:m] = self.f0[:,:m]+.065*self.rng.standard_normal((b,m))
            self.k[:,:m] = np.clip(self.k[:,:m]+.15*self.rng.standard_normal((b,m)),.2,.998)
            self.a = np.clip(self.a+.35*noise[3],9,25)
            self.c = np.clip(self.c+[.82,.58,.67][self.i]*noise[4],42,70)
            self.v = .83*self.v+.17*noise[5]
            self.h = np.clip(self.h+self.v+.39*noise[6],4,19)
            self.s = np.clip(self.s+.15*noise[7],-2.4,2.4)
            r = stroke(self.p,self.k)
            x,y = self.c+self.a*r,self.h+self.s*r
            # Marginalize over subpixel reflector jitter and a missing-echo state.
            strength = [39,42,33][self.i]*np.minimum(tip,.32)+[64,42,76][self.i]*shaft
            likelihood = .7+np.exp(np.minimum(strength-[7.55,7.6,6.6][self.i],[5.7,4.6,5.1][self.i]))
            padded = np.pad(likelihood,((0,0),(2,2),(0,0)),mode="reflect")
            m = cv2.GaussianBlur(padded.reshape(-1,112),(7,5),.97,sigmaY=.64)
            m = m.reshape(b,28,112)[:,2:-2]
            ix,iy = x.astype(int),y.astype(int)
            fx,fy = x-ix,y-iy
            weights = ((1-fx)*((1-fy)*m[self.rows,iy,ix]+fy*m[self.rows,iy+1,ix])
                       +fx*((1-fy)*m[self.rows,iy,ix+1]+fy*m[self.rows,iy+1,ix+1]))
            # Normalize inside each independent cine before systematic resampling.
            weights /= weights.sum(1,keepdims=True)
            cdf = weights.cumsum(1)
            cdf[:,-1]=1.
            positions = (np.arange(n)+self.rng.random((b,1)))/n
            ids = np.stack([np.searchsorted(a,z) for a,z in zip(cdf,positions)])
            for name in ('a','c','p','k','f','f0','s','v','h'):
                setattr(self,name,getattr(self,name)[self.rows,ids])
            self.x = x[self.rows,ids]
            self.y = y[self.rows,ids]
        r = stroke(self.p+1.86*self.f+.14*self.f0,self.k)
        future = np.column_stack(((self.c+self.a*r).mean(1),
                                  (self.h+1.45*self.v+self.s*r).mean(1)))
        pos = np.column_stack((self.x.mean(1),self.y.mean(1)))
        self.t += 1
        return np.hstack((pos,future))*.35


def limit(origin, target, r):
    d = target-origin
    return origin+d/np.maximum(1.,np.linalg.norm(d,axis=1,keepdims=True)/r)
