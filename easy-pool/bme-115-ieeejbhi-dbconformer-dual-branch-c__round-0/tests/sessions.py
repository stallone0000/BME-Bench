import numpy as np

families = ['contact', 'blink', 'motion', 'burst', 'blackout', 'combined']
t = np.arange(1024)/256
basis = np.maximum(0, 1-abs(2*t-np.arange(9)[:, None]))
bins = np.arange(513)


def session(index):
    rng = np.random.default_rng(756293+index*817)
    family = index//2
    xy = np.array([(x, y) for y in (-1,0,1) for x in range(-3,4) if not x == 0 or y >= 0])
    centers = xy[[7,11,*rng.choice(20,6,replace=False)]]
    fields = np.exp(-((xy[:,None]-centers)**2).sum(2)/rng.uniform(.65,3,(1,8)))
    modes = np.linalg.qr(fields + rng.normal(0,.14,(20,8)))[0]
    sigma = rng.uniform(.32,.66,(20,1))
    for j in range(6):
        def wave(center, width):
            ft = rng.normal(size=513)+1j*rng.normal(size=513)
            ft *= np.exp(-.5*((bins/4-center)/width)**2)
            w = np.fft.irfft(ft)
            return w/w.std()
        component = []
        for k in range(8):
            start = rng.uniform(.5,1.2)
            active = ((t>start)&(t<start+1.7))
            env = 1 - (.75 if k%2 == j%2 else .18)*active + .65*np.exp(-((t-start-2)/.27)**2)
            component.append(wave(5,16)+env*(1.3*wave(rng.uniform(8,13),1.1)+wave(rng.uniform(16,29),2)))
        ft = np.fft.rfft(component)
        ft[:,(bins<16)|(bins>160)] = 0
        x = modes @ np.fft.irfft(ft)
        x *= rng.uniform(3.6,5.2)/x.std()
        pilot = rng.uniform(3.7,5.2)*np.sin(2*np.pi*rng.uniform(68,99)*t+rng.uniform(-3,3))
        eye = wave(2,2)*3 + .35*x[1]
        motion = 3*wave(48,26) + .42*x[10]
        for _ in range(4):
            eye += (65 if family in (1,5) else 24)*np.exp(-((t-rng.uniform(0,4))/.08)**2)
            motion += (22 if family in (2,5) else 8)*wave(38,19)*np.exp(-((t-rng.uniform(0,4))/.15)**2)
        g = rng.uniform(.65,1.42,(20,9))
        if family in (0,5):
            g[rng.choice(20,4,False),:2] = [.5,1.55]
        gain = g@basis
        y = gain*(x+pilot)+rng.normal(0,.23,g.shape)@basis*eye+rng.normal(0,.19,g.shape)@basis*motion
        y += sigma*rng.normal(size=x.shape)
        valid = rng.random(x.shape)>.07
        for c in range(20):
            for _ in range(7):
                n = rng.integers(1024)
                valid[c,n:n+rng.integers(4,17)] = False
            for _ in range(6 if family in (3,5) else 3):
                n = rng.integers(1010)
                y[c,n:n+12] += rng.choice([-1,1])*rng.uniform(12,60)*np.hanning(12)
        for c in rng.choice(20,3,False):
            n = rng.integers(800)
            valid[c,n:n+(165 if family == 0 else 80)] = False
        for n in rng.integers(1020,size=4 if family in (4,5) else 1):
            valid[:,n:n+4] = False
        bad = rng.random(x.shape)<.016
        y[bad] += rng.normal(0,32,bad.sum())
        valid[abs(y)>62] = False
        start = 30 + (index*199+j*103)%920
        valid[6:11,start:start+26] = False
        y[~valid] = 0
        yield dict(y=y, valid=valid, modes=modes, pilot=pilot, aux=np.stack([eye,motion]),
                   basis=basis, sigma=sigma), x, gain
