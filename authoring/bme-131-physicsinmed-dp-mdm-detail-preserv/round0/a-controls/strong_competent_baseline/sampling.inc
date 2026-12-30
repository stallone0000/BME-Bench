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
        # Accelerated complex TV with soft smooth phase constraint.
        ph = gaussian_filter(z,1.3)
        foreground = np.minimum(1.,abs(ph)/.045)
        ph /= abs(ph)+1.e-8
        confidence = np.clip((abs(z)-.04)/.12,0.,1.)
        z = z - .64j*confidence*ph*(z*ph.conj()).imag
        strength = .018*(.72**step)+.16*self.noise
        target = tv(z,strength)*foreground
        frac = .5 if correct else 1-(.004/.08)**(2/24) if step<24 else 1
        return image+(target-image)/frac
