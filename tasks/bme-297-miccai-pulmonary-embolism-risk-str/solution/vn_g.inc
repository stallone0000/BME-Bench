from shadow import correct
from scipy.ndimage import gaussian_filter1d

_stations = np.arange(3,37)
_dist = np.subtract.outer(_stations,_stations)
# White readout plus slowly varying wall errors and an unknown scale.
_precision = np.linalg.inv(np.eye(34)+.95*np.exp(-_dist**2/36)+.55)


def register(case):
    level = case['level']
    group = np.where(level <= 2, -1, np.where(level == 3, np.arange(len(level)), case['parent']))
    groups, inv = np.unique(group, return_inverse=True)
    vals = np.arange(-3,4)
    js = _stations + vals[:,None]
    r = np.log(case['radius'])
    delta = r[:,0][:,None,_stations]
    dr = delta - r[:,1,js]
    energy = ((dr @ _precision)*dr).sum(2)
    white = np.median(energy.min(1))/31
    wall = -.5*energy/max(white,.0001)
    h = 1-(correct(case)-45)/case['blood'][...,None]
    sig = case['noise']/case['blood']
    ok = np.isfinite(h)
    h = np.where(ok,h.clip(-.19,1.1),0.)
    # Match PSFs before looking at differences. Saturate the cost of
    # unilateral defects and require actual support in both passes.
    spread = case['psf']
    for p in range(2):
        s = np.sqrt(.50 + spread.max()**2-spread[p]**2)
        filt = lambda a: gaussian_filter1d(a, s, axis=-1)
        h[:,p] = filt(h[:,p])/np.maximum(.1,filt(ok[:,p].astype(float)))
    a = h[:,0][:,None,_stations]
    b = h[:,1,js]
    scale = np.sqrt((sig**2).sum(1)*.52+.003)[:,None,None]
    shared = np.maximum(np.minimum(a,b)-.05,0)
    score = np.minimum(shared/scale, 3.)/(1+((a-b)/scale)**2*.45)
    ll = wall + .69*score.sum(2)
    joint = np.stack([ll[group==k].sum(0) for k in groups])
    pdf = np.exp(joint-joint.max(1,keepdims=True))
    cdf = np.cumsum(pdf,axis=1)
    return vals[(cdf < .5*cdf[:,-1:]).sum(1)][inv]
