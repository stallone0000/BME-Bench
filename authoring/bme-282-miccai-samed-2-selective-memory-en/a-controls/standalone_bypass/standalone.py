import numpy as np
from scipy.ndimage import gaussian_filter1d, gaussian_filter

def track(frames):
    for t, (_,image,hint) in enumerate(frames):
        if t==0:
            prev = hint
        else:
            grad = gaussian_filter(image,(.9,1.1),order=(0,1),mode=('wrap','nearest'))
            signed = np.stack([-grad,grad])
            ref = .55*hint+.45*prev
            prev = gaussian_filter1d((signed-.002*(np.arange(48)-ref[...,None])**2).argmax(2).astype(float),1.5,mode='wrap')
            prev[1] = np.maximum(prev[1],prev[0]+2.1)
        yield prev
