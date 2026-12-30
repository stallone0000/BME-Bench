import numpy as np

class CTReconstructor:
    def __init__(self,data):
        self.q = data
        self.d = data['encoder'].copy()
        self.b = data['flat'].copy()

    def project(self,f):
        return np.stack([m@u.ravel() for m,u in zip(self.q['rays'],f)]).reshape(self.q['y'].shape)

    def back(self,g):
        return np.stack([m.T@u.ravel() for m,u in zip(self.q['rays'],g)]).reshape(self.q['reference'].shape)

    def mix(self,a,d):
        v = np.pad(a,[(0,0),(0,0),(1,1)])
        return .56*a+.22*(v[...,2:]+v[...,:-2])+d[...,None]*.5*(v[...,2:]-v[...,:-2])

    def A(self,f):
        return self.mix(self.project(f),self.d)

    def AT(self,g):
        return self.back(self.mix(g,-self.d))

    def apply_data_consistency(self,x,stage):
        from scipy.optimize import minimize
        from scipy.ndimage import convolve1d
        from scipy.signal import lfilter
        q = self.q
        h = float(q['spread'])
        mask = q['mask']
        active = q['valid'].any(2)
        nx,nd = x.size,active.sum()
        if not stage:
            self.latent = q['reference'].copy()
        start = np.r_[self.latent.ravel(),4*self.d[active],.55*self.b]
        def unpack(v):
            self.d[active] = v[nx:nx+nd]/4
            self.b = v[nx+nd:]/.55
            return v[:nx].reshape(x.shape)
        def blur(u):
            for axis in (1,2):
                u = convolve1d(u,[h,1-2*h,h],axis=axis)
            return u
        def seq(u):
            return u.swapaxes(0,1).reshape(-1,len(self.b))
        def grid(u):
            return u.reshape(-1,2,len(self.b)).swapaxes(0,1)
        I,a = q['fluence'][...,None],q['soft'][...,None]
        w = q['fraction']
        resp = np.zeros(self.d.size)
        resp[0] = 1-w.sum()
        extra = np.zeros((self.d.size,self.b.size))
        for weight,r,init in zip(w,q['retention'],q['memory']):
            powers = r**np.arange(self.d.size)
            resp[1:] += weight*(1-r)*powers[:-1]
            extra += weight*powers[:,None]*init
        def conv(u,adj=False):
            step = -1 if adj else 1
            return grid(lfilter(resp,[1.],seq(u)[::step],axis=0)[::step])
        scale = [1.,.14,.035,.014][stage]
        tv = [.09,.046,.023,.014][stage]
        eps = [.03,.009,.003,.001][stage]
        inv = q['valid']*(.0045/q['sigma'])**2
        def cost(v):
            material = unpack(v)
            z = blur(material)*mask
            p = self.project(z)
            l = self.mix(p,self.d)
            lo = I*a*np.exp(-.036*l)
            hi = I*(1-a)*np.exp(-.018*l)
            f = conv(lo+hi)+grid(extra)
            res = -np.log(f/I)/.026+self.b/I-q['y']
            huber = np.hypot(scale,res)
            val = np.sum(inv*scale*(huber-scale))
            dr = inv*scale*res/huber
            gb = (dr/I).sum((0,1))
            dl = conv(dr/(.026*f),True)*(.036*lo+.018*hi)
            padded = np.pad(p,((0,0),(0,0),(1,1)))
            gd = .5*np.sum(dl*(padded[...,2:]-padded[...,:-2]),2)
            dz = self.AT(dl)
            if q['epoch']:
                diff = z-q['reference']
                mag = np.hypot(diff,eps*1.5)
                val += .032*mag.sum()+12*np.sum((self.b-q['flat'])**2)
                dz += .032*diff/mag
                gb += 24*(self.b-q['flat'])
            if stage:
                val += .04*np.sum((z-x)**2)
                dz += .08*(z-x)
            grad = blur(dz*mask)
            for axis in (1,2,0):
                delta = np.diff(material,axis=axis)
                mag = np.hypot(delta,eps)
                lam = tv if axis else .55*tv
                val += lam*mag.sum()
                grad -= np.diff(lam*delta/mag,axis=axis,prepend=0.,append=0.)
            return val,np.r_[grad.ravel(),gd[active]/4,gb/.55]
        bounds = [(0,2.5)]*nx+[(-1.6,1.6)]*nd+[(-.825,.825)]*self.b.size
        result = minimize(cost,start,method='L-BFGS-B',jac=True,bounds=bounds,
                          options=dict(maxiter=[380,450,530,650][stage],ftol=1e-11))
        self.latent = unpack(result.x).copy()
        z = blur(self.latent)*mask
        if stage==3:
            z -= .4*(x-self.prev)
        self.prev = z.copy()
        return z.clip(0,2.5),self.d,self.b,int(h>.14),.85
