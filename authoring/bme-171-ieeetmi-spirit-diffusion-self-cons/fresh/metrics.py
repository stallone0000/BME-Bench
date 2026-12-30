import numpy as np


def norm(a):
    return np.linalg.norm(a.ravel())


def measure(scan, target, img, poses):
    truth, clean, mag, roi, ref = target
    pred = np.linalg.norm(img, axis=0)
    fg = mag > .1*mag.max()
    sampled = scan['labels'] >= 0
    k = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img,axes=(1,2)),
                                    norm='ortho'),axes=(1,2))
    def grad(a):
        return np.stack([np.roll(a,-1,i)-a for i in [0,1]])
    y, x = (np.indices(mag.shape)-len(mag)//2)/len(mag)
    dy, dx, off = poses[scan['labels']].transpose(2,0,1)
    model = np.exp(1j*(off-2*np.pi*(dy*y+dx*x))) * k
    residual = norm((model-scan['data'])[:,sampled])/norm(scan['data'])
    return np.array([
        norm((pred-mag)[fg])/norm(mag[fg]),
        norm((k-clean)[:,~sampled])/norm(clean[:,~sampled]),
        norm(grad(pred-mag)[:,roi])/norm(grad(mag)[:,roi]),
        norm(np.imag(img*truth.conj())[:,fg])/norm(abs(truth[:,fg])**2),
        residual,
    ])
