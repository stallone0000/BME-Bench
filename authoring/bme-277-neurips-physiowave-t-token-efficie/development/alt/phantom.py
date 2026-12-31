"""Independent volume-conduction sessions, stationary electrode geometry."""
import numpy as np

# C, Hz, generators, losses, bad contacts, instrument SD, local SD, dominant fault, rhythm
ROUTES = [
    (24,256,5,6,4,.14,.10,0,10),
    (32,512,7,9,6,.18,.12,1,3),
    (24,256,6,7,4,.16,.09,2,13),
    (32,256,6,12,5,.15,.13,3,8),
    (32,512,7,11,5,.20,.09,4,20),
    (24,256,5,8,4,.18,.11,5,6),
    (24,512,6,6,5,.19,.10,6,11),
    (32,256,7,10,6,.16,.14,7,4),
    (24,512,5,9,3,.15,.11,1,18),
    (32,512,6,10,7,.19,.12,2,9),
    (24,256,6,7,5,.17,.11,4,15),
    (32,256,7,12,5,.14,.12,6,7),
]

def rms(x):
    return np.sqrt(np.mean(x*x, axis=-1, keepdims=True)).clip(1e-9)

def session(seed, i, B=32):
    c, fs, k, lost, damaged, noise, local, fault, rhythm = ROUTES[i]
    r = np.random.default_rng([seed, i])
    T, L = 4*fs, fs//2
    t = np.arange(T)/fs
    f = np.fft.rfftfreq(T, 1/fs)
    def colored(d, envelope):
        x = np.fft.irfft(np.fft.rfft(r.normal(size=(B,d,T)))*envelope)
        return x/rms(x)

    # Hemisphere sensors and distributed equivalent dipoles in a homogeneous conductor.
    def dome(n):
        z = (np.arange(n)+.5)/n
        a = 2.4*np.arange(n) + r.uniform(0,6.28)
        return np.stack([np.sqrt(1-z*z)*np.cos(a),np.sqrt(1-z*z)*np.sin(a),z],1)
    scalp = dome(c)[r.permutation(c)]
    for _ in range(100):
        disp = scalp[:,None] - dome(k)[None]*r.uniform(.37,.61,(k,1))
        fields = (disp*r.normal(size=(k,3))).sum(-1)/np.linalg.norm(disp,axis=-1)**3
        fields -= fields.mean(0)
        fields /= np.std(fields,0)
        fields /= np.linalg.norm(fields,axis=1,keepdims=True)
        if np.linalg.cond(fields)<6 and (np.linalg.qr(fields)[0]**2).sum(1).max()<.62:
            break
    # Smooth amplitude-modulated rhythms, focal spindle bursts, coloured background.
    bg = (1+f)**(-.72)/(1+(f/40)**6)
    center = r.uniform(4,25,(B,k,1))
    center[:,::2] = rhythm + r.normal(size=(B,(k+1)//2,1))
    wave = colored(k, np.exp(-.5*((f-center)/1.35)**2))
    env = .55 + .45*np.sin(r.uniform(1,6,(B,k,1))*t+r.uniform(0,6,(B,k,1)))
    src = .63*colored(k,bg) + env*wave
    src += np.exp(-((t-r.uniform(.4,3.6,(B,k,1)))/.23)**2)*np.sin(2*np.pi*13*t)
    src /= rms(src)
    truth = fields @ src + local*colored(c,1/(1+(f/34)**5))
    truth = truth.reshape(B,c,8,L)
    # Independent satellite clock restarts after the synchronous calibration block.
    d = fs//24
    shifts = np.zeros((B,c))
    shifts[12:, c*2//3:] = r.uniform(-d,d,(B-12,c-c*2//3))
    idx = (np.arange(T)[None,None,:]-shifts[...,None]).clip(0,T-1)
    left = idx.astype(int)
    frac = idx-left
    flat = truth.reshape(B,c,T)
    analog = ((1-frac)*np.take_along_axis(flat,left,axis=2) +
              frac*np.take_along_axis(flat,(left+1).clip(0,T-1),axis=2)).reshape(truth.shape)
    x = analog + noise*r.normal(size=truth.shape)
    missing = np.zeros((B,c,8),bool)
    bad = missing.copy()
    for b in range(B):
        order = r.permutation(c)
        for j in range(8):
            if j == 0 or r.random()>.28:
                order = r.permutation(c)
            missing[b,order[:lost],j] = True
            bad[b,order[lost:lost+damaged],j] = True
    n = bad.sum()
    u = t[:L]
    z = r.normal(size=(n,L))
    p = r.uniform(0,2*np.pi,(n,1))
    v = u-r.uniform(.04,.46,(n,1))
    kind = r.integers(0,8,n)
    kind[r.random(n)<.55] = fault
    shapes = [np.sin(2*np.pi*r.uniform(.3,2,(n,1))*u+p),
              z*np.exp(-(v/.10)**2),
              (v>=0)*np.exp(-np.maximum(v,0)/.08),
              np.sin(2*np.pi*r.choice([50,60],(n,1))*u+p),
              np.sin(2*np.pi*r.uniform(6,17,(n,1))*u+p),
              np.cumsum(z,axis=-1), np.tanh(40*v), z]
    amp = np.exp(r.uniform(np.log(.28), np.log(2.8),(n,1)))
    for h,w in enumerate(shapes):
        sel = kind==h
        z[sel] = w[sel]/rms(w[sel])
    artifact = amp*z*r.choice([-1,1],(n,1))
    drop = r.random(n)<.15
    artifact[drop] = -.92*analog[bad][drop]
    x[bad] += artifact
    trust = (~missing).astype(float)
    trust[bad] = 1/(1+(rms(artifact)[:,0]/.55)**2)
    x[missing] = 0
    return (fs, x.reshape(B,c,T).astype('f'), missing,
            truth.reshape(B,c,T).astype('f'), bad, trust, shifts)
