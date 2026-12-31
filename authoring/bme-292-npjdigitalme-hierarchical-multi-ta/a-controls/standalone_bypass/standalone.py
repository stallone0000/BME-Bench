"""Independent file-based waveform and stride-rate estimator."""
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.signal import periodogram

def process(walk):
    x = walk.copy()
    t = np.arange(len(x))
    for a in x.T:
        good = np.isfinite(a)
        a[:] = PchipInterpolator(t[good],a[good])(np.clip(t,t[good][0],t[good][-1]))
    restored = gaussian_filter1d(x,1,axis=0)
    z = restored.reshape(len(x),4,3,3)
    g = z[:,:,0]-z[:,:,1]
    z[:,:,0] = z[:,:,1]+9.81*g/np.linalg.norm(g,axis=2,keepdims=True)
    f,p = periodogram(z[:,2:,2].reshape(len(t),6),100,axis=0,nfft=4096)
    mask = (f>=.5)&(f<=1.6)
    return restored, f[mask][p[mask].sum(1).argmax()]

if __name__=='__main__':
    for file in Path('.').glob('*.npz'):
        inp = np.load(file)
        y,rate = process(inp['walk'])
        np.savez(file.with_suffix('.out.npz'),walk=y,rate=rate)
