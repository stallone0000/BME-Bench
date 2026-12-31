from pathlib import Path
import numpy as np
import torch
from ct2xrays import get_residual

stats = np.fromfile(Path(__file__).with_name("stats.f32"), "<f4").reshape(98,24,24,24)
mu, sigma = stats[:2]
modes = stats[2:]


def smooth(d, weight):
    # Robust first and second differences with reduced penalty at slips.
    A = np.diff(np.eye(24,dtype='f'),axis=0)
    B = np.diff(A,axis=0)
    x = d
    for _ in range(3):
        t = .17/np.sqrt(.17**2+(x@A.T)**2)
        mat = np.eye(24,dtype='f') + weight*(A.T@(t[:,:,None]*A) + B.T@B*.32)
        x = np.linalg.solve(mat, d[...,None])[...,0]
    return x


def shift(d):
    q = np.arange(40,dtype='f') - d[...,None]
    l = np.floor(q)
    a = np.clip(l.astype(int),0,38)
    return a, (q-l)


def gather(p,ab):
    a,b = ab
    u = np.take_along_axis(p,a,axis=-1)
    return u + b*(np.take_along_axis(p,a+1,axis=-1)-u)


class Guidance:
    def __init__(self, detector, angles, blank, counts, scatter):
        self.detector = detector
        self.valid = counts >= 0
        self.paths = -torch.log((counts / blank - scatter).clamp_min(1e-4)) / .183
        self.y = self.paths.numpy()
        self.w = self.valid.numpy().astype('f')
        self.A = detector.matrix.numpy()
        self.V = len(angles)
        self.x = mu
        self.d = np.zeros((self.V,24),'f')
        self.center = mu
        self.pr = self.project(mu)
    def project(self,x):
        return (x.reshape(24,576)@self.A.T).reshape(24,self.V,40).transpose(1,0,2)

    def calibrate(self,p,scale):
        losses, values = [], []
        for k in range(-2,2):
            b = np.roll(p,k,axis=2)
            h = np.roll(p,k+1,axis=2)-b
            r = self.y-b
            w = self.w
            for _ in range(3):
                a = ((w*h*r).sum(2)/((w*h*h).sum(2)+1e-5)).clip(0,1)
                e = r-h*a[...,None]
                w = self.w / np.sqrt(1+(e/scale)**2)
            losses.append((self.w*np.sqrt(scale**2+e**2)).sum(2))
            values.append(a+k)
        best = np.choose(np.argmin(losses,axis=0),values)
        self.d = smooth(best,.85).clip(-2,2)
        self.d[:2] = 0

    def offsets(self,i,clean):
        self.calibrate(self.project(self.x), .26+i*.001)
        return torch.from_numpy(self.d.copy())

    def correct(self,i,clean,offsets,residual,gradient):
        # Denoised prediction enters the data term with robust influence.
        x0 = clean.numpy()
        a,b = shift(self.d)
        idx = (a + np.arange(a.size//40).reshape(-1,24,1)*40).ravel()
        def back(r):
            u = np.bincount(idx, ((1-b)*r).ravel(),minlength=a.size)
            u += np.bincount(idx+1, (b*r).ravel(),minlength=a.size)
            return (u.astype('f').reshape(-1,24,40).transpose(1,0,2).reshape(24,-1)@self.A).reshape(mu.shape)
        den = (x0-.006*back(self.w*np.clip(residual.numpy(),-.7,.7))).clip(0,2)

        y = x = self.x
        prior = (.012/(.001+sigma**2+(modes*modes).sum(0))).clip(.03,6)
        beta = .16 if i else .44
        step = .86/(self.V*22+19)
        for j in range(15 if i else 50):
            r = gather(self.project(y),(a,b)) - self.y
            scale = .55 + i*.0015
            g = back(self.w*r/np.sqrt(1+(r/scale)**2))
            g += prior*(y-self.center) + beta*(y-den)
            for dim in range(3):
                d = np.diff(y,axis=dim)
                d *= .074/np.sqrt(.0025+d*d)
                low,high=[slice(None)]*3,[slice(None)]*3
                low[dim],high[dim]=slice(None,-1),slice(1,None)
                g[tuple(low)]-=d
                g[tuple(high)]+=d
            new = (y-step*g).clip(0,1.85)
            y = new + (j/(j+3))*(new-x)
            x = new
        self.x=x
        return torch.from_numpy(x)
