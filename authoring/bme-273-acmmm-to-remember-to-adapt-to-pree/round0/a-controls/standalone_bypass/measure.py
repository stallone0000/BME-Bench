import numpy as np


def measure(clip):
    # Single-file chrominance pulse extraction with a rate estimate.
    r, g, b = clip[:,:8].mean(1).T
    x, y = 3*r-2*g, 1.5*r+g-1.5*b
    pulse = -x+x.std()/max(y.std(),1e-12)*y
    power = abs(np.fft.rfft(pulse*np.hanning(len(x)),1800))**2
    return pulse, power[40:180].argmax()+40
