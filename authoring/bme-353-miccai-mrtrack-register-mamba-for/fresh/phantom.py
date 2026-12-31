"""Rectified, in-plane envelope phantom, all internal geometry in pixels."""
import cv2
import numpy as np

# frequency Hz, half-stroke, corner shape, probe excursion, blur,
# shadow duration, interference, speckle, phase modulation
REGIMES = [
    (1.,21,.995, .7,.8,4, .55,1.,.02),
    (1.,21,.99, 3,.85,5,.75,1.,.04),
    (1.1,19,.98, 3,1.,5,.96,1.12,.06),
    (1.25,17,.93,2,1.1,4,1.3,1.1,.09),
    (1.5,16,.76,3.5,.95,4,1.1,1.26,.12),
    (1.85,17,.55,2,.95,5,.9,1.25,.15),
    (2.,18,.44,2,.85,3,1.35,1.15,.1),
    (2.15,15,.68,4,1.,4,1.1,1.2,.16),
    (2.35,14,.38,3,1.2,5,1.,1.15,.13),
    (2.55,16,.58,3,1.1,3,1.25,1.2,.18),
    (2.7,14,.34,4,1.,4,1.,1.35,.14),
    (2.85,13,.65,3,1.15,4,1.15,1.25,.2),
]
B, N, H, W = 16, 96, 24, 112
PITCH = .35


def make(index, seed):
    rng = np.random.default_rng([seed,index])
    u, g = rng.uniform, rng.standard_normal
    freq, amp, shape, drift, blur, length, clutter, grain, mod = REGIMES[index]
    t = np.arange(N)[None,:]
    def col(lo,hi):
        return u(lo,hi,(B,1))
    def wave(lo,hi):
        return np.sin(t*col(lo,hi)+col(0,2*np.pi))
    rate = freq*col(.96,1.04)*(1+mod*wave(.09,.24)+.024*g((B,N)))
    phase = col(0,2*np.pi) + np.cumsum(rate,axis=1)*(2*np.pi/30)
    stroke = np.arcsin(shape*np.sin(phase))/np.arcsin(shape)
    dx = drift*wave(.05,.15)
    dy = .72*drift*wave(.08,.19)
    x = col(48,64)+dx+amp*col(.93,1.07)*(1+.045*wave(.06,.18))*stroke
    y = col(9.5,13.5)+dy+col(-1.6,1.6)*stroke+.55*wave(.08,.22)
    truth = np.stack([x,y],-1)
    # Two unobserved drift fields move coherent tissue and the guide differently.
    yy,xx = np.mgrid[:H,:W].astype('f')
    tissue = []
    for i in range(B):
        iq = cv2.GaussianBlur(g((H,W,2)).astype('f'),(5,5),.94,sigmaY=.65)
        tex = np.log1p(7*np.linalg.norm(iq,axis=-1))
        base = 64+grain*20*(tex-tex.mean())/tex.std()
        for _ in range(4):
            line = u(0,H)+u(-.18,.18)*(xx-56)
            base += u(18,58)*np.exp(-.5*((yy-line)/u(.6,1.4))**2)
        tissue.append(base)
    tissue = np.array(tissue,dtype='f')
    shadow = np.ones((B,N))
    for i in range(B):
        for k in (9,31,54,76):
            start = k+rng.integers(0,11)
            shadow[i,start:start+length] = u(.01,.21)
    gain = col(.92,1.08)+.11*wave(.12,.3)
    slope = col(-.045,.045) + .02*wave(.1,.18)
    # Intermittent coherent point echoes on competing trajectories.
    gx = col(45,68)+col(13,25)*wave(.15,.58)
    gy = col(6,17)+2*wave(.05,.21)
    ga = clutter*col(85,146)*np.clip(.54+wave(.2,.53),0,1)
    angle = col(30,60)
    strength = 1.0+.17*np.cos(np.deg2rad(angle*3-90))
    frames = []
    for j in range(N):
        bg = np.stack([cv2.remap(im,xx-np.float32(tx),yy-np.float32(ty),
                       cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                       for im,tx,ty in zip(tissue,dx[:,j],dy[:,j])])
        def at(v):
            return v[:,j,None,None].astype('f')
        a = xx-at(x)-g((B,1,1)).astype('f')*.4
        b = yy-at(y)-g((B,1,1)).astype('f')*.27
        v = at(shadow)
        # Shaft, distal reflector and trailing reverberation in log display units.
        shaft = np.exp(-.5*((b-a*at(slope))/.91)**2)*np.clip(-a,0,1)
        shaft *= (38+13*g((B,1,W)).astype('f'))*(.32+.68*v)
        width = blur + .055*np.abs(at(x)-at(np.roll(x,1,axis=1))) if j else blur
        tip = np.exp(-.5*((a/(1.47*width))**2+(b/blur)**2))
        needle = shaft + v*tip*u(115,164,(B,1,1)).astype('f')
        echo = np.roll(needle,4,axis=1)
        echo[:,:4] = 0
        point = at(ga)*np.exp(-.5*(((xx-at(gx))/1.65)**2+((yy-at(gy))/1.04)**2))
        image = at(gain)*(bg + strength.astype('f')[:,:,None]*(needle+.33*echo)+point)
        image += grain*10*g(image.shape).astype('f')
        frames.append(np.clip(np.rint(image),0,255).astype('uint8'))
    return np.stack(frames), truth
