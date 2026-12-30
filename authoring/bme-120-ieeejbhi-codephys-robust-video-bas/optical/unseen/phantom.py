import numpy as np
from metrics import errors

# bpm, persistence, light, reflected color, shot noise, occlusions, gap lengths
profiles = {
 'slow': (51,.18,4,4,.10,2,[2]),
 'fast': (127,.26,4,5,.10,3,[1]),
 'acceleration': (99,.24,5,5,.10,4,[2]),
 'light': (78,.17,16,4,.09,3,[2]),
 'memory': (94,.64,4,4,.09,2,[2]),
 'color': (84,.26,5,13,.10,3,[1]),
 'glare': (72,.22,4,5,.10,18,[2]),
 'dropout': (68,.24,4,4,.09,3,[4,3,2]),
 'weak': (83,.20,4,4,.14,3,[2]),
 'drift': (92,.25,5,6,.10,4,[2]),
 'references': (75,.23,6,5,.09,9,[2]),
 'combined': (103,.39,7,7,.12,8,[2,2])}
t = np.arange(300)/30
tau = 2*np.pi
def pulse(rng,bpm,kind,read):
    for _ in range(250):
        u = lambda: rng.uniform(0,tau)
        resp = tau*rng.uniform(.18,.33)*t+u()
        f = bpm+rng.uniform(-4,4)+rng.uniform(2,5)*np.sin(resp)
        f += (24 if kind=='acceleration' else 4)*(t/5-1)
        q = u()+tau*np.cumsum(f)/1800
        p = (1+.09*np.cos(resp+.8))*(np.sin(q)+rng.uniform(.10,.23)*np.sin(2*q+u())
              +rng.uniform(.025,.065)*np.sin(3*q+u()))+.035*np.sin(resp)
        p = (p-p.mean())/p.std()
        y,j = read(p)
        z = errors(p,y,j,j,np.arange(64.),np.zeros(1))
        if np.all(z[[0,1,2,5,6,7]] < [.105,.215,.115,.5,2.01,1.63]):
            return p,j
    raise ValueError(kind)

def make(kind,n,read):
    rng = np.random.default_rng(73508412+31*list(profiles).index(kind)+n)
    bpm,L,A,B,N,O,gaps = profiles[kind]
    p,j = pulse(rng,bpm,kind,read)
    r,c = np.mgrid[-1:1:8j,-1:1:8j].reshape(2,-1)
    X = np.stack([r*0+1,r,c,r*c,r*r,c*c])
    ref = np.zeros((8,8),bool)
    for a,b in np.ndindex(4,4):
        ref[2*a+rng.integers(2),2*b+rng.integers(2)] = True
    ref = ref.flatten()
    G = rng.uniform(3.6,8.7,64)*(1-.14*r*r)
    G[rng.choice(64,6,replace=False)] *= .025
    if kind=='weak': G *= .52
    G[ref] = 0
    h = np.array([rng.uniform(.22,.38),1.,rng.uniform(.36,.54)])
    lag = L*(1+.21*np.cos(t*2.3+n))
    lag[0] = 0
    def waves(lo,hi,k):
        return np.sin(tau*(t[:,None]*rng.uniform(lo,hi,k)+rng.random(k)))
    light = (waves(.3,2.3,6)+.45*waves(.12,.5,6))@X*A
    drift = waves(.03,.17,64)*(9 if kind=='drift' else 1.6)
    color = B*(waves(.35,2.4,64)+.55*waves(.15,.55,64)+
               waves(bpm/60-.06,bpm/60+.06,1)*rng.uniform(-1,1,64))
    ach = 16*waves(.1,2,1)+5*waves(.2,1.9,64)
    d = (ach[...,None]+color[...,None]*[1,0,-1]+
         (light+drift+color*rng.uniform(-1,1,64)+p[:,None]*G)[...,None]*h)
    for k in range(1,300):
        d[k] += lag[k]*(d[k-1]-d[k])
    rgb = rng.uniform(.40,.80,(64,3))*np.exp(-d/1000)
    for _ in range(O):
        start = rng.integers(0,273)
        length = rng.integers(6,27)
        site = rng.choice(np.where(ref)[0]) if kind=='references' else rng.integers(64)
        mask = ((r-r[site])**2+(c-c[site])**2)<.10
        block = rgb[start:start+length,mask]
        block += rng.uniform(.14,.85)*np.hanning(length)[:,None,None]*(rng.uniform(.05,1.4,3)-block)
    rgb += N/1000*np.sqrt(rgb)*rng.normal(size=rgb.shape)
    rgb = np.clip(np.rint(rgb*4095),1,4095)/4095
    for length in gaps:
        k = rng.integers(12,285)
        rgb[k:k+length] = np.nan
    return (rgb.reshape(300,8,8,3).astype('f'),ref.reshape(8,8),h,lag),p,j,G.reshape(8,8)
