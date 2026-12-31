from scipy.fft import fft2, ifft2, fftshift, ifftshift
from scipy.ndimage import gaussian_filter


def regularize(y, sens, shot, sigma):
    # Real positive fluid profiles on a slowly varying complex background.
    axes = (-2,-1)
    s = ifftshift(sens, axes=axes)
    data = ifftshift(y, axes=axes)
    mask = ifftshift(shot>=0)
    def step(x):
        r = data - fft2(s*x[:,None],norm='ortho')*mask
        return (s.conj()*ifft2(r,norm='ortho')).sum(1)

    def smooth(x, scale):
        return gaussian_filter(x, scale, mode=('nearest','wrap','wrap'))
    def unit(x):
        return x/(abs(x)+1e-9)

    j,h,w = y.shape[0], *shot.shape
    r,a,b = np.meshgrid(np.linspace(-1,1,j), 2*np.fft.fftfreq(h), 2*np.fft.fftfreq(w), indexing='ij')
    basis = np.stack([a**l*b**(k-l) for k in range(5) for l in range(k+1)]
                     + [r,r*a,r*b,r*r],-1).reshape(j*h*w,-1)
    def screen(x, prev):
        weight = np.minimum(abs(x),.4).ravel()**1.5
        wt = basis.T*weight
        err = np.angle(x*prev.conj()).ravel()
        beta = np.linalg.solve(wt@basis+.0001*np.eye(len(wt)),wt@err)
        return (prev*np.exp(1j*(basis@beta).reshape(x.shape))).astype('complex64')

    x = step(np.zeros_like(y[:,0]))
    phase = np.full_like(x,unit(x.sum()))
    phase = screen(x,phase)
    # Synthesis with a subvoxel PSF and an adaptive residual tissue component.
    def psf(q):
        return smooth(q,(.46,.48,.48))
    latent = np.maximum((x*phase.conj()).real,0)
    z = latent.copy()
    out = []
    for i in range(68):
        p = psf(z)*phase
        resid = step(p)
        if i in (5,13,25,50):
            phase = screen(p+resid,phase)
        b = z+psf((resid*phase.conj()).real)
        if i%4 == 0:
            tissue = smooth(np.clip(b,0,.062),(.9,1.15,1.15))
            support = smooth(np.maximum(b,0),(.55,.52,.52))
            weight = 1/(1+(support/.115)**4)
        lam = .023*np.exp(-i/11)+sigma*.54
        clean = np.maximum(0,b - lam*weight)
        alpha = weight*.34
        new = alpha*tissue + (1-alpha)*clean
        z = new + (i/(i+4))*(new-latent)
        latent = new
        if i in (18,39,67):
            out.append(psf(latent)*phase)
    return fftshift(np.stack(out),axes=axes)
