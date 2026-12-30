import numpy as np
from scipy.spatial.transform import Rotation
from physics import poses, response, swept

# phase index, sweep, shortening, secondary bend, cross-plane phase, center frequency,
# lag, load spread, location of the two moving exclusion bands
FAMILIES = [
    (0,1.5,.68,.22, .6, 1,.16,.009, 13,25),
    (1,-2.6,.58,.30,1.5,2,.28,.008, 16,23),
    (2,3.2,.65,.19,2.6,1,.32,.010, 12,22),
    (5,-1.7,.71,.22,2.2,3,.31,.011, 14,21),
    (8,2.9,.64,.29,1.1,3,.34,.010, 14,24),
    (9,-4.3,.62,.23,1.8,1,.22,.008, 16,28),
]


def unit(a):
    return np.stack((np.cos(a), np.sin(a)), -1)


def case_at(index, seed):
    i, sweep, h, b, phase, freq, lag, spread, near, far = FAMILIES[index]
    rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
    n = 33
    t = np.linspace(0, 1, n)
    w = np.pi*t
    pulse = np.sin(w)**2
    base = rng.uniform(-np.pi, np.pi)
    psi = base + sweep*(t-.5) + .18*np.sin(2*freq*w) + rng.uniform(-.06,.06)*pulse
    beta = phase + .28*np.sin(2*w + i)
    # A compressed double bend with rolling bending plane and a distal scan.
    main = unit(psi)[:,None] * np.array([1,-1,-1,1])[None,:,None]
    cross = unit(psi+beta)[:,None] * np.array([1,-3,3,-1])[None,:,None]
    x = pulse[:,None,None] * (h*main + b*cross) * rng.uniform(.98,1.02)
    x += .08 * unit(base + i + 2*w)[:,None] * np.array([1,0,-1,1])[None,:,None]
    x[:,3] += .095 * unit(base - 2*freq*w + 1)
    x[:,0] += .06 * unit(base + 2.3*w + phase)
    load = np.arange(-1,2)[:,None,None]
    phi = (2*w[:,None] + np.arange(4)*1.8 + phase + rng.uniform(-.18,.18))
    l = lag + .055*np.sin(phi) + load * spread*(1.2+.6*np.cos(phi))
    gain = np.broadcast_to(np.eye(2), (3,n,4,2,2)).copy()
    gain[...,0,0] += .045*np.sin(phi) + spread*load*np.cos(phi)
    gain[...,1,1] -= .037*np.cos(phi) + spread*load*np.sin(phi)
    gain[...,1,0] += .027*np.cos(phi) + spread*load*.5
    gain[...,0,1] -= .018*np.sin(phi) + spread*load*.4
    # The calibration tensor is specified in the local test-bench axes.
    frame = np.array([[np.cos(base),-np.sin(base)],[np.sin(base),np.cos(base)]])
    gain = frame @ gain @ frame.T
    bias = (.004*unit(phi + base) + (.13*spread*load)[...,None]*unit(1.7*phi + base))
    c = dict(start=x[0],goal=x[-1],gain=gain,lag=l,bias=bias)
    frames = poses(response(x, c))
    p, r = frames[...,:3,3], frames[:,:,-1,:3,:3]
    c['position'] = p[1,:,-1] + (.24*pulse[:,None])*np.column_stack((
        unit(base+9*w+phase), np.sin(11*w+phase)))
    spin = np.column_stack((unit(base-9*w),np.cos(8*w+phase)))
    c['rotation'] = r[1] @ Rotation.from_rotvec(.006*pulse[:,None]*spin).as_matrix()
    centers, radii = [], []
    for k, disk in enumerate((near,far)):
        curve = p[1,:,disk]
        tangent = p[1,:,disk+1] - p[1,:,disk-1]
        tangent /= np.linalg.norm(tangent,axis=1)[:,None]
        count = 3 + (i + 2*k) % 3
        for f in range(count):
            rad = rng.uniform(5.,10.)
            normal = np.column_stack((unit(base + phase + 2*np.pi*f/count +
                    .35*np.cos(2*w+i+k)+rng.uniform(-.24,.24)+k), np.zeros(n)))
            normal -= tangent * (tangent*normal).sum(1)[:,None]
            normal /= np.linalg.norm(normal,axis=1)[:,None]
            offset = 1.2 + .7*(1+np.cos(2*freq*w+2*f+i))
            centers.append(curve + (rad + 3.5 + offset[:,None])*normal)
            radii.append(rad)
    c.update(centers=np.stack(centers,1),radii=np.array(radii))
    # Set obstacle stand-off on the full calibrated sweep.
    for j in range(len(radii)):
        part = dict(centers=c['centers'][:,j:j+1],radii=c['radii'][j:j+1])
        c['radii'][j] += gaps_external(p,part) - rng.uniform(.72,1.05)
    order = rng.permutation(len(radii))
    c['centers'] = c['centers'][:,order]
    c['radii'] = c['radii'][order]
    return c


def gaps_external(p, c):
    return np.min(swept(p - c['centers'])) - 3.5 - c['radii'][0]
