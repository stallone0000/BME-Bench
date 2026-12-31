import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter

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
        self.G, fg = bank(4,10)
        self.reg = np.r_[.002+.00036*freq**2, .002+.00036*freq**2, 2+.055*fg**2]
        self.state = np.zeros(len(self.reg))
        self.vel = self.state.copy()
        self.grid = np.pad(calibration,10,mode='edge')

    def posterior_sample(self, measurements, mask, previous, seed):
        lines = np.flatnonzero(mask[0,:,-1])
        y = measurements[:,lines,-1].ravel()
        b = self.B[:,lines].reshape(len(y),-1)
        g = self.G[:,lines].reshape(len(y),-1)
        row = self.y[:,lines].ravel()
        col = self.x[:,lines].ravel()
        forecast = self.state + .73*self.vel
        # Dampen poorly observed gain modes more quickly than tissue velocity.
        forecast[98:] = .94*self.state[98:] + .31*self.vel[98:]
        # Sequential receiver calibration using a predicted tissue template.
        fast = ~np.isin(lines,self.reference_lines)
        pred = map_coordinates(self.ref,[row+b@forecast[:49],col+b@forecast[49:98]],
                               order=1,mode='nearest') + g@forecast[98:]
        model = pred.reshape(96,12)[:,fast]
        obs = y.reshape(96,12)[:,fast]
        ident = np.tile(np.eye(8),(96,1))
        depth = np.repeat(np.linspace(-1,1,96),8)
        design = np.c_[ident,depth[:,None]*ident,model.ravel()-.3]
        coeff = np.r_[np.median(obs-model,axis=0),np.zeros(9)]
        diff = (obs-model).ravel()
        valid = ((obs>0)&(obs<1)).ravel()
        for scale in [.10,.065,.04,.035]:
            err = diff-design@coeff
            wt = valid/(1+(err/scale)**2)
            mat = design.T*wt
            coeff = np.linalg.solve(mat@design+np.diag([.2]*16+[.15]),mat@diff)
            coeff[-1] = np.clip(coeff[-1],-.38,.42)
        adjusted = .30+(obs.ravel()-.30-design[:,:16]@coeff[:16])/(1+coeff[-1])
        residual = adjusted-model.ravel()
        # Suppress strong transient clutter and censored samples.
        adjusted = model.ravel()+valid*residual/(1+(residual/.105)**4)
        y = y.copy()
        y.reshape(96,12)[:,fast] = adjusted.reshape(96,8)
        p = forecast.copy()
        h = self.grid
        for it in range(5):
            r = np.clip(row + b@p[:49]+10,.01,114.99)
            c = np.clip(col + b@p[49:98]+10,.01,114.99)
            i,j = r.astype(int),c.astype(int)
            r -= i
            c -= j
            v = h[i,j]
            dr, dc = h[i+1,j]-v, h[i,j+1]-v
            cross = h[i+1,j+1]-v-dr-dc
            e = y - (v+r*dr+c*dc+r*c*cross+g@p[98:])
            J = np.column_stack([(dr+c*cross)[:,None]*b,(dc+r*cross)[:,None]*b,g])
            weight = 1/np.sqrt(1+(e/(.085 if it<2 else .041))**2)
            W = J.T*weight
            lhs = W@J
            reg = self.reg * (1.8 if it<2 else .65)
            lhs.flat[::len(p)+1] += reg
            p += np.linalg.solve(lhs, W@e + reg*(forecast-p))
        self.vel = .25*self.vel + .75*(p-self.state)
        self.state = p
        r = self.y+self.B@p[:49]
        c = self.x+self.B@p[49:98]
        im = map_coordinates(self.ref,[r,c],order=1,mode='nearest') + self.G@p[98:]
        err = y.reshape(96,12)-im[:,lines]
        delta = np.arange(96)[:,None]-lines
        kernel = np.exp(-.5*(delta/2.3)**2)
        im += gaussian_filter(err,(.65,0)) @ (kernel/np.maximum(1,kernel.sum(1,keepdims=True))).T
        sy,sx = np.gradient(im)
        uncertainty = np.minimum(1,abs(delta).min(1)*.42)
        # Antithetic perturbations for residual strain and decorrelation.
        noise = np.clip(np.median(abs(err)) * 1.8, .014, .030)
        dx = np.sqrt(noise**2 + uncertainty*(.30*sx)**2)
        dy = .30*sy*uncertainty
        particles = np.stack([im+dx, im-dx, im+dy, im-dy]).clip(0,1)
        refs = self.reference_lines
        particles[:,:,refs] = measurements[:,refs,-1]
        if previous is None:
            previous = np.broadcast_to(measurements,(4,96,96,3))
            return np.concatenate([previous[...,:2],particles[...,None]],axis=-1)
        return np.concatenate([previous[...,1:],particles[..., None]],axis=-1)
