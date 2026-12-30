import physics,numpy as np,time
def fft2c(x):
    h,w = x.shape[:2]
    spectrum = np.fft.fft2(x,axes=(0,1))
    return (np.fft.fftshift(spectrum,axes=(0,1))*(1/np.sqrt(h*w))).astype('c8')

def ifft2c(kspace):
    h,w = kspace.shape[:2]
    spectrum = np.fft.ifftshift(kspace,axes=(0,1))
    return (np.fft.ifft2(spectrum,axes=(0,1))*np.sqrt(h*w)).astype('c8')
rng=np.random.default_rng(124)
for h,w,c in [(34,38,6),(40,36,7),(36,42,6),(38,34,8),(42,40,7),(32,36,6)]:
    for dtype in ['c8','c16']:
        z=(rng.normal(size=(h,w,c))+1j*rng.normal(size=(h,w,c))).astype(dtype)
        for f,g in [(physics.fft2c,fft2c),(physics.ifft2c,ifft2c)]:
            if not np.array_equal(f(z),g(z)): print(h,dtype,f.__name__,abs(f(z)-g(z)).max())
for f in [physics.fft2c,fft2c]:
    start=time.monotonic()
    for _ in range(1000): f(z)
    print(f,time.monotonic()-start)
