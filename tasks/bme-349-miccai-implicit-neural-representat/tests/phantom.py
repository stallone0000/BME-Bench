"""Synthetic short-axis acquisitions. All distances in millimetres."""
import numpy as np
from scipy.ndimage import gaussian_filter

# peak contraction, twist, translation, regional shear, tag pitch,
# decay, local dropout, complex noise, observer error, area gain
PROFILES = [
    (.16,.12,3,1.4,9,.51,.45,.075,.60,.034),
    (.20,.09,3,1.1,8,.47,.58,.070,.65,.010),
    (.12,.25,3,1.3,9,.50,.50,.070,.60,.030),
    (.16,.16,6,1.0,7,.45,.61,.072,.75,.025),
    (.11,.13,3,2.6,8,.53,.65,.070,.65,.045),
    (.15,.18,4,1.4,8,.72,.52,.073,.65,.030),
    (.14,.14,3,1.5,9,.51,.95,.068,.75,.030),
    (.15,.13,3,1.3,8,.40,.55,.115,.60,.020),
    (.17,.15,4,1.2,7,.51,.54,.070,1.1,.035),
    (.09,.09,3,2.0,9,.49,.57,.082,.70,.062),
    (.17,.21,4,1.5,7,.55,.70,.077,.70,.025),
    (.13,.15,5,1.8,8,.62,.65,.083,.80,.050),
]


def lattice(radii, count, layers, offset):
    angle = (np.arange(count)+offset) * (2*np.pi/count)
    return (np.stack([np.cos(angle),np.sin(angle)],1)[:,None,:]
            *np.linspace(*radii,layers)[None,:,None]).reshape(-1,2)


def generate(seed, profile):
    rng = np.random.default_rng(seed)
    U = rng.uniform
    shortening, rotation, shift, severity, pitch, fade, dropout, noise, obs, expansion = PROFILES[profile]
    radii = np.array([U(20,22),U(31,33)])
    mid = radii.mean()
    times = np.r_[0, np.array([.12,.24,.36,.48,.63,.80])+U(-.015,.015,6)]
    es = U(.34,.42)
    def pulse(t, peak):
        return np.sin(np.pi/2 * np.where(t<peak,t/peak,1-(t-peak)/(.93-peak)))**2

    direction, orientation, phase, zone = U(-np.pi,np.pi,4)
    sign = rng.choice([-1,1])
    twist_gradient = U(-.008,.004)
    eccentricity = U(-.044,.044)
    wave = U(.105,.145)
    delay = U(-.06,.09)
    Q = np.array([[np.cos(orientation), -np.sin(orientation)],
                  [np.sin(orientation), np.cos(orientation)]])
    def warp(x, t, inverse=False):
        s = pulse(t,es)
        a = 1+expansion*s
        c = mid**2 * (1-(1-shortening)**2+expansion)*s
        b = severity*pulse(t,es+delay)
        gain = np.exp(eccentricity*s)
        trans = shift*np.array([np.cos(direction)*pulse(t,es+.05),
                                np.sin(direction)*pulse(t,es-.035)])
        def twist(r):
            return sign*(rotation*pulse(t,es+.018)+twist_gradient*(r-mid)*s)
        if inverse:
            z = (x-trans)@Q
            v = z[...,1] - .62*b*np.sin(wave*z[...,0]+phase-.7)
            u = z[...,0] - b*np.sin(wave*v+phase)
            z = np.stack([u/gain, v*gain],-1)@Q.T
            r = np.sqrt(((z*z).sum(-1)+c)/a)
            theta = np.arctan2(z[...,1],z[...,0])-twist(r)
            return r[...,None]*np.stack([np.cos(theta),np.sin(theta)],-1)
        r = np.linalg.norm(x,axis=-1)
        radius = np.sqrt(a*r*r-c)
        theta = np.arctan2(x[...,1],x[...,0])+twist(r)
        z = (radius[...,None]*np.stack([np.cos(theta),np.sin(theta)],-1))@Q
        v = z[...,1]/gain
        u = z[...,0]*gain + b*np.sin(wave*v+phase)
        return np.stack([u,v+.62*b*np.sin(wave*u+phase-.7)],-1)@Q.T + trans

    axis = np.arange(96)-47.5
    grid = np.stack(np.meshgrid(axis,axis),-1)
    images = []
    k = 2*np.pi/pitch
    base = U(-np.pi,np.pi,2)
    for i,t in enumerate(times):
        ref = warp(grid,t,True)
        r = np.linalg.norm(ref,axis=-1)
        angle = np.arctan2(ref[...,1],ref[...,0])
        mask = 1/(1+np.exp((abs(r-mid)-np.ptp(radii)/2-1.3)/.65))
        amp = mask*(1-fade*t/.8)*(1-dropout*np.exp(6*(np.cos(angle-zone-2*t)-1))*(i>0))
        phi = k*ref + base + .31*np.sin(.115*ref[...,::-1]+phase)
        # Correlated phase drift and occasional contamination from adjacent tissue.
        drift = gaussian_filter(rng.normal(size=ref.shape), (2.3,2.3,0))*0.48
        raw = amp[...,None]*np.exp(1j*(phi+drift))
        if i and (i+profile)%3 == 0:
            raw += .29*np.exp(9*(np.cos(angle-zone+.23)-1))[...,None]*np.exp(1j*(k*grid+base+1))
        raw += noise*(rng.normal(size=ref.shape)+1j*rng.normal(size=ref.shape))
        images.append(raw)
    points = lattice(radii,24,7,U(0,1))
    tracks = np.array([warp(points,t) for t in times])
    anchors = tracks[1:] + obs*rng.normal(size=tracks[1:].shape)
    bad = rng.random(anchors.shape[:2]) < .13
    anchors[bad] += rng.normal(size=anchors[bad].shape)*4.
    for row in anchors:
        row[rng.choice(len(points),120,replace=False)] = np.nan
    probe = lattice(radii,48,9,U(0,1))
    delta = np.eye(2)*1e-4
    F = np.array([np.stack([(warp(probe+d,t)-warp(probe-d,t))/2e-4
                            for d in delta],-1) for t in times[1:]])
    E = (F.swapaxes(-1,-2)@F-np.eye(2))*.5
    case = dict(images=np.array(images),times=times,radii=radii,pitch=float(pitch),
                points=points,anchors=anchors)
    return case, (tracks,probe,E)
