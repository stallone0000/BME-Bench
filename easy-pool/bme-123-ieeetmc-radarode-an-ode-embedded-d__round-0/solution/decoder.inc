        return extract(radar, quiet, kernel, count)


import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d, gaussian_filter1d


def precision(x, q):
    # Fit common motion and diagonal receiver noise jointly.
    q = q - gaussian_filter1d(q, 12, axis=1)
    var = np.var(np.diff(q, n=3), axis=1)/20
    for _ in range(3):
        w = q/np.sqrt(var[:,None])
        a = np.linalg.eigh(w@w.T)[1][:,-4:]*np.sqrt(var[:,None])
        a = np.linalg.qr(a)[0]
        var = np.var(q-a@(a.T@q),axis=1)/(1-(a*a).sum(1)).clip(.4)
    # Receiver-local bursts raise the conditional variance for a short time.
    # High frequency differences reject both slow motion and cardiac energy.
    residual = x-a@(a.T@x)
    hf = np.diff(residual, n=3, prepend=residual[:, :3])/np.sqrt(20*var[:,None])
    scale = uniform_filter1d(hf**2, 21, axis=1)
    block = 8
    ind = np.arange(4,x.shape[1]+4,block).clip(max=x.shape[1]-1)
    weights = 1/(var[:,None]*np.where(scale[:,ind]>2.7,scale[:,ind],1))
    # Reuse the stationary operator between receiver disturbances.
    active = np.any(scale[:,ind]>2.7,axis=0)
    index = np.cumsum(active)*active
    weights = np.column_stack((1/var, weights[:,active]))
    wa = weights.T[:,:,None]*a
    p = np.eye(len(x))*weights.T[:,:,None] - wa@np.linalg.inv(a.T@wa)@wa.transpose(0,2,1)
    return p, index, block


class Filter:
    def __init__(self, h, p, index, block, n):
        self.h = h
        self.p = p[index]
        self.block = block
        self.n = n
        # Time-specific inner products, including adjacent-shift cross terms.
        v = p@np.hstack(h)
        self.gram = []
        for shift in (0,1):
            prev = np.roll(h,shift,axis=2)
            prev[:,:,:shift]=0
            dots = np.einsum('bicl,dcl->bidl', v.reshape(len(p),50,2,65).transpose(0,2,1,3),prev)
            # Each entry contributes at center = sample - tap + 32.
            cum = np.pad(np.cumsum(dots,axis=-1),((0,0),(0,0),(0,0),(1,0)))
            g = np.zeros((n,2,2))
            for off in range(-32,32+block):
                lo = max(0,32-off)
                hi = min(65,32-off+block)
                if lo>=hi:
                    continue
                js = np.arange(len(index))*block + off
                keep = (js>=0)&(js<n)
                g[js[keep]] += (cum[:,:,:,hi]-cum[:,:,:,lo])[index[keep]]
            self.gram.append(g)

    def measure(self, x):
        y = np.pad(x,((0,0),(0,len(self.p)*self.block-self.n)))
        y = (self.p@y.reshape(50,-1,self.block).transpose(1,0,2)).transpose(1,0,2).reshape(50,-1)
        # Project all channel vectors in one multiply and sum along lags.
        taps = self.h.transpose(0,2,1).reshape(130,50)
        dots = taps @ np.pad(y[:,:self.n],((0,0),(32,32)))
        self.b = sum(dots[j::65,j:j+self.n] for j in range(65)).T
        self.coef = np.linalg.solve(self.gram[0],self.b[...,None])[...,0]
        self.snr = np.sqrt(np.maximum(0,(self.coef*self.b).sum(1)))
        self.snr[self.coef[:,0]<=0]=0
        return self

    def evaluate(self, center, posture):
        j = np.floor(center).astype(int)
        f = center-j
        g,c = self.gram
        h = np.stack([np.ones_like(posture), posture],-1)
        value = (((1-f)[:,None]*self.b[j]+f[:,None]*self.b[j+1])*h).sum(1)
        mat = ((1-f)**2)[:,None,None]*g[j]+(f*f)[:,None,None]*g[j+1]
        mat += (2*f*(1-f))[:,None,None]*c[j]
        norm = np.einsum('ij,ijk,ik->i', h,mat,h)
        return value/np.sqrt(norm), value/norm

    def localize(self, centers, p, offsets):
        t = (centers[:,None]+offsets).clip(1,self.n-2)
        val,amp = self.evaluate(t.ravel(),np.repeat(p,len(offsets)))
        val = val.reshape(t.shape)
        j = val.argmax(1)
        ix = np.arange(len(j)),j
        return t[ix],amp.reshape(t.shape)[ix], val[ix]


def path(a,b,k):
    # Primary proposals require a compatible closure. Counted shortest path
    # with soft timing bounds and robust rewards for high-energy returns.
    peaks = find_peaks(a.snr,distance=18)[0]
    peaks = peaks[(peaks>55)&(peaks<a.n-90)]
    second = b.snr[peaks[:,None]+np.arange(38,75)].max(1)
    benefit = np.log(a.snr[peaks]+.01)+np.log(second+.01)
    gap = peaks[None,:]-peaks[:,None]
    cost = .00001*(gap-165)**2
    cost[(gap<89)|(gap>254)] = 1e6
    first = np.where((peaks>=96)&(peaks<=159),0.,1e5)-benefit
    routes = []
    for _ in range(k-1):
        choices = first[:,None]+cost
        routes.append(choices.argmin(0))
        first = choices.min(0)-benefit
    sel = [np.argmin(first+np.where((peaks>=a.n-155)&(peaks<=a.n-100),0.,1e5))]
    for link in routes[::-1]:
        sel.append(link[sel[-1]])
    return peaks[sel[::-1]]


def extract(radar, quiet, kernel, count):
    radar = radar - gaussian_filter1d(radar, 12, axis=1)
    p, index, block = precision(radar,quiet)
    a,b = [Filter(h,p,index,block,radar.shape[1]).measure(radar) for h in kernel]
    centers = path(a,b,count)
    return a,b,centers,radar
