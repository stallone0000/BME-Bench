from scipy.fft import fft2, ifft2, fftshift, ifftshift
from scipy.ndimage import gaussian_filter


def regularize(y, sens, shot, sigma):
    # Accelerated proximal gradient with isotropic, complex 3D TV.
    axes = (-2,-1)
    s = ifftshift(sens, axes=axes)
    data = ifftshift(y, axes=axes)
    mask = ifftshift(shot>=0)
    def step(x):
        r = data - fft2(s*x[:,None],norm='ortho')*mask
        return (s.conj()*ifft2(r,norm='ortho')).sum(1)

    def grad(x):
        d = np.stack([np.roll(x,-1,k)-x for k in range(3)])
        d[0,-1]=0
        return d
    def adj(p):
        return sum(np.roll(v,1,k)-v for k,v in enumerate(p))
    x = step(np.zeros_like(y[:,0]))
    q = grad(x)*0
    z = x.copy()
    out = []
    for i in range(90):
        v = z + step(z)
        lam = sigma*[.85,.45,.21][i//30]
        if i%6==0:
            sm = gaussian_filter(v,(.76,1.4,1.4),mode=('nearest','wrap','wrap'))
            phase = sm/(abs(sm)+1e-9)
        # soft phase constraint for partially sampled Fourier acquisitions
        v = .65*v+.35*phase*np.maximum((v*phase.conj()).real,0)
        for _ in range(6):
            q += grad(v-adj(q))/12
            q /= np.maximum(1, np.sqrt((abs(q)**2).sum(0))/lam)
        new = v-adj(q)
        k = i%30
        z = new + k/(k+3)*(new-x)
        x = new
        if k==29:
            out.append(x)
            z = x
    return fftshift(np.stack(out),axes=axes)
