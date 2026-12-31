"""Independent nominal-bank estimator with median pulse width and median calibration."""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

for source in Path(sys.argv[1]).glob('input*.npz'):
    s = np.load(source)
    diameter = s['diameter']
    F = len(diameter)
    E = len(s['width'])
    lead = s['ve'].reshape(F,-1,4,20).mean(2)
    dz = np.median(np.linalg.norm(np.diff(s['xyz'].reshape(F,-1,3),axis=1),axis=-1))
    a = gaussian_filter1d(lead,1.2,axis=1)
    af = np.gradient(np.gradient(a,dz,axis=1),dz,axis=1)
    strength = np.array([abs(af@p.T).max(1) for p in s['pattern']])
    tau = np.full(F, np.median(s["width"]))
    rho = np.nanmedian(s['measured']*strength/(1+tau[None,:,None]/s['width'][:,None]),axis=(0,2))
    np.savez(source.with_name('out'+source.name[5:]),mix=np.full((E,4),.25),
             gain=np.ones((E,20)),rho=rho.clip(.5,180),tau=tau)
