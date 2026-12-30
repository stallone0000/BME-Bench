"""Detector-plane simulation. All histories stay in physical pixel coordinates."""
import numpy as np
from scipy.ndimage import gaussian_filter


def flex_trace(t, a, rng):
    phase = rng.uniform(0, 2*np.pi, 3)
    u = 8*np.cos(a+phase[0]) + 3*np.sin(3*a+phase[2])
    v = 7*np.sin(a+phase[1]) + 2*np.sin(4*a+phase[0])
    # Small mechanical settling at a gantry speed change.
    v += rng.choice([-3., 3.]) * (t > rng.uniform(.3, .7))
    return (np.stack([u,v], axis=1) + rng.normal(0,.22,(len(t),2))).astype('f')


def readout(p, shift, t, spec, rng):
    n,h,w = p.shape
    angles = np.arange(8)*np.pi/8
    axes = np.stack([np.cos(angles),np.sin(angles)],1)
    # Optical displacement gauges. One intermittent specular return.
    gauges = shift @ axes.T + rng.normal(0,.22,(n,8))
    gauges[np.arange(n), rng.randint(8,size=n)] += rng.choice([-1,1],n)*rng.uniform(3,9,n)
    gain = 1 + .12*np.sin(2*np.pi*t+rng.uniform(0,6))
    gain *= np.where(t<rng.uniform(.3,.56), .83, 1.16)
    gain *= 1+rng.normal(0,.012,n)
    monitor = gain[:,None] + rng.normal(0,.003,(n,7))
    monitor[np.arange(n), rng.randint(7,size=n)] += rng.uniform(-.2,.2,n)
    # Filtration switches on a different clock from gain.
    soft = np.where((np.arange(n)//rng.randint(2,6))%2, .68,.23)
    scatter = rng.uniform(.064,.094) * (1+.16*np.sin(8*t))
    mix = np.array([.18,.105]) * rng.uniform(.88,1.14)
    retain = np.exp(-np.diff(t,prepend=t[0])[:,None]/np.array([.026,.105]))
    reset = rng.randint(n//2,4*n//5)
    retain[reset] = 0
    frac = soft[:,None,None]
    tr = frac*np.exp(-1.31*p)+(1-frac)*np.exp(-.79*p)
    scatter_map = gaussian_filter(1-tr, (0,2,2), radius=(0,4,4), mode='mirror')
    incident = gain[:,None,None]*(tr+scatter[:,None,None]*scatter_map)
    incident = rng.poisson(incident*spec.i0_photons)/spec.i0_photons
    state = np.zeros((2,h,w))
    raw = np.empty_like(incident)
    for k in range(n):
        r = retain[k,:,None,None]
        state = r*state+(1-r)*incident[k]
        raw[k] = (1-mix.sum())*incident[k]+np.tensordot(mix,state,axes=1)
    raw += rng.normal(0,spec.elec_sigma/spec.i0_photons,raw.shape)
    logs = -np.log(np.maximum(raw,1/spec.i0_photons))
    bad = np.zeros_like(logs,dtype=bool)
    bad[:,rng.rand(h,w)<spec.defect_pixel_frac] = True
    for j in range(spec.n_defect_stripes):
        idx = rng.rand(n)<.55
        if j%2:
            bad[idx,rng.randint(5,h-5),:] = True
        else:
            bad[idx,:,rng.randint(5,w-5)] = True
    logs[bad] = rng.choice([0.,6.],bad.sum())
    return dict(projections=logs.astype('f'), invalid=bad, gauge=gauges.astype('f'),
                monitor=monitor.astype('f'), soft=soft.astype('f'), scatter=scatter.astype('f'),
                mix=mix.astype('f'), retain=retain.astype('f'))
