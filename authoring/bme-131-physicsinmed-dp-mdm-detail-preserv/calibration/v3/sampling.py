import numpy as np
from scipy.ndimage import gaussian_filter


def tv(x, weight, n=8):
    a = np.zeros_like(x)
    b = np.zeros_like(x)
    z = x
    for _ in range(n):
        a += .123*(z-np.roll(z,1,0))
        b += .123*(z-np.roll(z,1,1))
        scale = np.maximum(1,np.sqrt(abs(a)**2+abs(b)**2)/weight)
        a /= scale
        b /= scale
        z = x - a - b + np.roll(a,-1,0) + np.roll(b,-1,1)
    return z


class Prior:
    def __init__(self, scan):
        self.noise = np.mean(scan['noise'])
        self.previous = None

    def estimate(self,image,k,band,sigma,step,stage,correct):
        t = step*6+stage*2+int(correct)
        beta = min(.85,t/(t+5))
        prev = self.previous
        self.previous = image
        z = image if prev is None else image+beta*(image-prev)
        blur = max(1.65,3.1-.18*step)
        low = gaussian_filter(z,blur)
        phase = low/(abs(low)+1.e-8)
        if step>=4:
            residual = (z*phase.conj()).imag
            phase *= np.exp(1j*gaussian_filter(residual,1.1)/(.035+gaussian_filter(abs(z),1.1)))
        mag = np.maximum(0,(z*phase.conj()).real)
        strength = .028*(.735**step)+.31*self.noise
        if step >= 3:
            edge = np.hypot(mag-np.roll(mag,1,0),mag-np.roll(mag,1,1))
            strength = strength*(.115+1.35/(1+(edge/(.045+sigma))**2))
        clean = tv(mag,strength)
        clean = np.maximum(0,clean-.00015)
        target = clean*phase
        frac = .5 if correct else 1-(.004/.08)**(2/24) if step<24 else 1
        return image+(target-image)/frac
