        if not hasattr(self, 'transfer'):
            self.epoch = 0
            self.transfer = np.zeros((2, 5, 2))
        active = ((0,1,2,3,4),(0,2),(1,3),(0,4))[self.epoch]
        self.epoch += 1
        noise = background(quiet[:,:1200])
        h = calibrate(quiet, kernel, self.transfer, active, noise)
        return extract(radar, noise, h, count)


import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d, gaussian_filter1d


def background(q):
    # Fit common motion and diagonal receiver noise jointly.
    q = q - gaussian_filter1d(q, 12, axis=1)
    var = np.var(np.diff(q, n=3), axis=1)/20
    for _ in range(3):
        w = q/np.sqrt(var[:,None])
        a = np.linalg.eigh(w@w.T)[1][:,-4:]*np.sqrt(var[:,None])
        a = np.linalg.qr(a)[0]
        var = np.var(q-a@(a.T@q),axis=1)/(1-(a*a).sum(1)).clip(.4)
    return a, var


def calibrate(quiet, kernel, state, active, background_fit):
    # Fit coded pilots across the entire aperture with two-step IRLS
    # so pilot-window receiver transients are detected on pilot-free residuals.
    a, var = background_fit
    delta = (np.roll(kernel,1,-1)-np.roll(kernel,-1,-1))/2
    bank = (np.arange(50)//10 == np.asarray(active)[:,None])
    design = np.stack([kernel[:,0],delta[:,0]],axis=1)
    design = design[:,:,None]*bank[None,None,:,:,None]
    design = design.transpose(0,2,1,3,4).reshape(2,-1,50,65)
    width = design.shape[1]
    def detrend(x):
        return x-gaussian_filter1d(x,10,axis=-1)
    segs = []
    for center,sign in [(1280,1.),(1480,-1.)]:
        segment = quiet[:,center-32:center+33]
        h = np.concatenate([design[0],sign*design[1]])
        segs.append((segment, detrend(segment), h, detrend(h)))
    noises = []
    for segment, _, _, _ in segs:
        power = np.mean(np.diff(segment, n=4, axis=1)**2,axis=1)/70
        noises.append(np.where(power>2.4*var,power,var))
    for it in range(2):
        gram, cross = 0., 0.
        for (_, dseg, _, dh), noise in zip(segs, noises):
            w = a/noise[:,None]
            precision = np.diag(1/noise) - w@np.linalg.solve(a.T@w,w.T)
            projected = (precision@dh).reshape(2*width,-1)
            gram += projected@dh.reshape(2*width,-1).T
            cross += projected@dseg.ravel()/1.2
        theta = np.linalg.solve(gram,cross).reshape(2,-1,2)
        g_clip = np.clip(theta[:,:,0], 0.68, 1.32)
        f_clip = np.clip(theta[:,:,1]/g_clip, -0.72, 0.72)
        theta[:,:,0] = g_clip
        theta[:,:,1] = g_clip*f_clip
        if it == 0:
            flat = theta.ravel()
            noises = []
            for segment, _, h, _ in segs:
                res = detrend(segment - 1.2*np.tensordot(flat, h, axes=(0,0)))
                power = np.mean(np.diff(res, n=4, axis=1)**2,axis=1)/70
                noises.append(np.where(power>2.2*var,power,var))
    state[:,list(active)] = theta
    gain, shift = state.repeat(10,axis=1).transpose(2,0,1)
    return kernel*gain[:,None,:,None] + delta*shift[:,None,:,None]


def precision(x, background_fit):
    a, var = background_fit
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
            center = np.arange(n)[:,None]
            blocks = (center-32)//block + np.arange(65//block+1)
            lo = blocks*block-center+32
            weights = index[blocks.clip(0,len(index)-1)]
            span = cum[weights,:,:,(lo+block).clip(0,65)]-cum[weights,:,:,lo.clip(0,65)]
            span[(blocks<0)|(blocks>=len(index))] = 0.
            self.gram.append(span.sum(1))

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
    peaks = find_peaks(a.snr,distance=25)[0]
    peaks = peaks[(peaks>55)&(peaks<a.n-90)]
    if len(peaks)<k:
        return np.linspace(120,a.n-125,k).astype(int)
    second = b.snr[peaks[:,None]+np.arange(38,75)].max(1)
    benefit = .02*a.snr[peaks]+np.log(a.snr[peaks]+.01)+np.log(second+.01)
    # An energetic primary-like event between selected beats is
    # consistent only if it is within the preceding return window.
    energy = np.maximum(a.snr[peaks]-14.,0.)
    gap = peaks[None,:]-peaks[:,None]
    cost = .00001*(gap-165)**2
    skipped = np.maximum(0,np.cumsum(energy)[None,:]-energy[None,:]
                         - np.cumsum(energy)[np.searchsorted(peaks,peaks+70,side='right')-1,None])
    cost += .23*skipped
    cost[(gap<89)|(gap>254)] = 1e6
    first = .23*(np.cumsum(energy)-energy)+np.where((peaks>=96)&(peaks<=159),0.,1e5)-benefit
    routes = []
    for _ in range(k-1):
        choices = first[:,None]+cost
        routes.append(choices.argmin(0))
        first = choices.min(0)-benefit
    sel = [np.argmin(first+np.where((peaks>=a.n-155)&(peaks<=a.n-100),0.,1e5))]
    for link in routes[::-1]:
        sel.append(link[sel[-1]])
    return peaks[sel[::-1]]


def extract(radar, noise, kernel, count):
    radar = radar - gaussian_filter1d(radar, 12, axis=1)
    p, index, block = precision(radar,noise)
    a,b = [Filter(h,p,index,block,radar.shape[1]).measure(radar) for h in kernel]
    centers = path(a,b,count)
    return a,b,centers,radar
