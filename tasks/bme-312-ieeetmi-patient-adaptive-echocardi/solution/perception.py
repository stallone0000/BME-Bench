import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from threadpoolctl import threadpool_limits

def bank(n, m):
    a = np.arange(96)[:, None] + .5
    def basis(k):
        return np.cos(a*np.arange(k)*np.pi/96)
    mat = np.einsum('yi,xj->yxij', basis(n),basis(m)).reshape(96,96,-1)
    i,j = np.indices((n,m))
    return mat, (i*i+j*j).ravel()


class Perception:
    def __init__(self, calibration):
        self.ref = calibration
        self.y, self.x = np.indices(calibration.shape)
        self.B, freq = bank(7,7)
        # Distinguish sector-wide depth trends from local distal shadows.
        along = (self.y-47.5)/47.5
        shade = np.exp(-.5*((self.x[...,None]-np.arange(4,96,6))/5.5)**2)
        shade *= (1/(1+np.exp((36-self.y)/7)))[...,None]
        self.G = np.dstack([np.ones_like(along),along,shade])
        self.reg = np.r_[.002+.00042*freq**2, .002+.00042*freq**2,
                         8,22,np.full(shade.shape[2],5.)]
        self.state = np.zeros(len(self.reg))
        self.vel = self.state.copy()
        self.grid = np.pad(calibration,10,mode='edge')

    @threadpool_limits.wrap(limits=1, user_api="blas")
    def posterior_sample(self, measurements, mask, previous, seed):
        lines = np.flatnonzero(mask[0,:,-1])
        y = measurements[:,lines,-1].ravel()
        b = self.B[:,lines].reshape(len(y),-1)
        g = self.G[:,lines].reshape(len(y),-1)
        row = self.y[:,lines].ravel()
        col = self.x[:,lines].ravel()
        forecast = self.state + .73*self.vel
        # Dampen poorly observed gain modes more quickly than tissue velocity.
        forecast[98:] = .89*self.state[98:] + .31*self.vel[98:]
        # Fast receivers share a compressor but individual angular offsets
        # and depth slopes can drift. Fit them in the observation space.
        fast = ~np.isin(lines,self.reference_lines)
        raw = np.tile(fast,96)
        indicators = np.tile(np.eye(len(lines))[:,fast],(96,1))
        A = np.column_stack([indicators, indicators*((row-47.5)/47.5)[:,None]])
        prior = np.r_[forecast,np.zeros(17)]
        ridge = np.r_[self.reg,np.full(8,2.),np.full(8,4.),.004]
        p = prior.copy()
        p[-17:-9] = np.median((y-self.ref[row,col]).reshape(96,-1)[:,fast],axis=0)
        h = self.grid
        for it in range(6):
            r = np.clip(row + b@p[:49]+10,.01,114.99)
            c = np.clip(col + b@p[49:98]+10,.01,114.99)
            i,j = r.astype(int),c.astype(int)
            r -= i
            c -= j
            v = h[i,j]
            dr, dc = h[i+1,j]-v, h[i,j+1]-v
            cross = h[i+1,j+1]-v-dr-dc
            model = v+r*dr+c*dc+r*c*cross+g@p[98:-17]
            amp = 1+raw*p[-1]
            e = y - model - (amp-1)*(model-.30) - A@p[-17:-1]
            J = np.column_stack([(amp*(dr+c*cross))[:,None]*b,
                                 (amp*(dc+r*cross))[:,None]*b,
                                 amp[:,None]*g,A,raw*(model-.30)])
            weight = 1/(1+(e/(.10 if it<2 else .043))**2)
            weight[raw & ((y==0)|(y==1))] = 0
            W = J.T*weight
            lhs = W@J
            reg = ridge * (1.5 if it<2 else .68)
            # Leave common-mode gain shifts nearly unpenalized.
            rhs = W@e + reg*(prior-p)
            for block in (slice(-17,-9),slice(-9,-1)):
                shrink = .998*reg[block][0]
                lhs[block,block] -= shrink/8
                rhs[block] += shrink*p[block].mean()
            lhs.flat[::len(p)+1] += reg
            p += np.linalg.solve(lhs, rhs)
            p[100:-17] = np.minimum(p[100:-17],.008)
            p[-1] = np.clip(p[-1],-.42,.48)
        corrected = .30+(y-.30-A@p[-17:-1])/(1+raw*p[-1])
        p = p[:-17]
        self.vel = .25*self.vel + .75*(p-self.state)
        self.state = p
        r = self.y+self.B@p[:49]
        c = self.x+self.B@p[49:98]
        im = map_coordinates(self.ref,[r,c],order=1,mode='nearest') + self.G@p[98:]
        err = corrected.reshape(96,-1)-im[:,lines]
        robust = 1/(1+(err[:,fast]/.053)**4)
        robust[(y[raw].reshape(96,-1)==0)|(y[raw].reshape(96,-1)==1)] = 0
        err[:,fast] *= robust
        delta = np.arange(96)[:,None]-lines
        kernel = np.exp(-.5*(delta/2.3)**2)
        im += gaussian_filter(err,(.65,0)) @ (kernel/np.maximum(1,kernel.sum(1,keepdims=True))).T
        sy,sx = np.gradient(im)
        uncertainty = np.minimum(1,abs(delta).min(1)*.42)
        # Antithetic perturbations for residual strain and decorrelation.
        noise = np.clip(np.median(abs(err)) * 2.45, .018, .034)
        dx = np.sqrt(noise**2 + uncertainty*(.30*sx)**2)
        dy = .30*sy*uncertainty
        particles = np.stack([im+dx, im-dx, im+dy, im-dy]).clip(0,1)
        refs = self.reference_lines
        particles[:,:,refs] = measurements[:,refs,-1]
        if previous is None:
            previous = np.broadcast_to(measurements,(4,96,96,3))
            return np.concatenate([previous[...,:2],particles[...,None]],axis=-1)
        return np.concatenate([previous[...,1:],particles[..., None]],axis=-1)
