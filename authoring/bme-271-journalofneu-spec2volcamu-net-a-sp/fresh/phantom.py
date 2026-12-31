import numpy as np
from scipy.ndimage import gaussian_filter1d
from instrument import maps, features, volumes

# bandwidth, spectral displacement, pickup strength, modes, dropout,
# transients, noise, late response bias, calibration contamination
families = [
    (1., .35, .9, 3,.06,.025,.15, 0,.09),
    (1.3,.8,1.1, 3,.03,.012,.14, .4,.06),
    (.85,.55,1.7,5,.06,.02,.14,-.7,.08),
    (1., .35,.7, 3,.18,.01,.16, 0,.07),
    (1., .45,.8, 3,.05,.07,.15,.5,.06),
    (1.2,.6,.8, 3,.06,.015,.21,0,.08),
    (1., .7,1.2, 4,.06,.018,.15,1.4,.15),
    (.9,.45,.9, 3,.09,.025,.16,-1.1,.22),
    (1.35,.5,1.5,5,.04,.01,.15,0,.06),
    (1., .75,1.2,4,.12,.025,.14,.5,.11),
    (1.1,.5,1.4,4,.08,.045,.16,-.6,.13),
    (.9,.7,1.5,5,.10,.03,.17,.8,.16),
]
N,M,E,S,F,T = 144,48,16,6,12,10


def generate(seed, regime, subject):
    g = np.random.default_rng([seed, regime, subject])
    rand, normal = g.random, g.standard_normal
    width,shift,amp,k,missing,spike,noise,late,bad = families[regime]
    # Scalp sensitivities for distributed sources under volume conduction.
    theta = np.arange(E)*2*np.pi/E
    phi = np.arange(S)*2*np.pi/S + g.uniform(-.17,.17,S)
    lead = .08+.92*np.exp(2.7*(np.cos(theta[:,None]-phi)-1))
    lead *= g.uniform(.87,1.13,(E,1))
    f = np.arange(F)
    center = g.permutation([2.,3.,3.,5.,7.,8.])+g.uniform(-.35,.35,S)
    sigma = width*g.uniform(.8,1.15,(S,1))
    def spectrum(c):
        return np.exp(-.5*((c[:,None]-f)/sigma)**2)
    spectra = spectrum(center)
    observed = spectrum(center+g.uniform(-shift,shift,S))
    # Smooth, signed synchronization/desynchronization with brief evoked peaks.
    t = np.arange(T)
    a = gaussian_filter1d(normal((N,S,T)),.92,axis=2,mode='reflect')*.52
    for _ in range(2):
        pulse = np.exp(-.5*((t-g.uniform(0,T,(N,S,1)))/g.uniform(.62,1.6,(N,S,1)))**2)
        a += (rand((N,S,1))<.65)*pulse*normal((N,S,1))*.81
    a = a.clip(-2,2)
    x = np.einsum('nst,es,sf->ntef',a,lead,observed,optimize=True)
    # Coherent residual gradient/ocular/muscular emissions across sensors and bands.
    for j in range(k):
        pos = g.uniform(0,2*np.pi)
        spatial = .2+.8*np.exp(g.uniform(1,4)*(np.cos(theta-pos)-1))
        band = np.exp(-.5*((f-g.uniform(0,11))/g.uniform(.6,3.))**2)
        pickup = spatial[:,None]*band + .04*normal((E,F))
        envelope = gaussian_filter1d(normal((N,T)),.55,axis=1)
        envelope *= (.35+1.6*(rand((N,1))<.3))*(1+.35*np.sin(np.arange(N)[:,None]/9+j))
        x += amp*envelope[:,:,None,None]*pickup
    # Electrode-specific broadband gain, heteroscedastic noise and lead faults.
    x += .27*normal((N,T,E,1))
    x += noise*g.uniform(.6,1.4,(1,1,E,1))*normal(x.shape)
    x += (rand((N,T,E,1))<spike)*normal(x.shape)*1.7
    x[rand((N,E))[:,None,:].repeat(T,1)<missing] = np.nan
    # Ellipsoidal brain slab with bilateral regional maps and satellite foci.
    z,y,u = np.mgrid[-1:1:6j,-1:1:16j,-1:1:16j]
    mask = (z*.82)**2+y*y+(u*1.09)**2<1
    atlas = []
    for p in phi:
        d = .51*np.cos(p)
        h = .61*np.sin(p)
        l = g.uniform(-.5,.5)
        primary = np.exp(-((u-d)**2+(y-h)**2+.35*(z-l)**2)/.065)
        satellite = np.exp(-((u+.72*d)**2+(y-.8*h)**2+.4*(z+l)**2)/.035)
        atlas.append((primary+.31*satellite)*mask)
    atlas = np.asarray(atlas)
    basis = maps(atlas,mask)
    # Region-specific delayed positive lobe and broad undershoot.
    lag = 25-2*t
    peak = g.uniform(7.4,11.6,(S,1))+late
    kernel = np.exp(-.5*((lag-peak)/g.uniform(1.55,3.3,(S,1)))**2)
    kernel /= kernel.sum(1,keepdims=True)
    kernel -= g.uniform(.01,.065,(S,1))*np.exp(-.5*((lag-peak-8)/3.7)**2)
    kernel *= g.uniform(.7,1.35,(S,1))
    b = np.sum(features(a,spectra)*kernel,axis=2)
    v = volumes(b,basis)
    paired = v[:M]+.095*normal(v[:M].shape)*mask
    paired += .06*normal((M,1,1,1))*mask
    paired += volumes((rand((M,1))<bad)*normal((M,S))*.65,basis)
    data = dict(power=x.transpose(0,2,3,1),lead=lead,spectra=spectra,
                atlas=atlas,mask=mask,paired=paired)
    data = {k:np.ascontiguousarray(v,dtype=np.float32 if k!='mask' else bool) for k,v in data.items()}
    return data,(a[M:],b[M:],v[M:])
