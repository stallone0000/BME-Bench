import numpy as np

# Hz, gain scale, illumination, reflected color, persistence, dark floor,
# drift, missing burst length, transient count
SCENES = {
    'slow':       (.91, 6, 4, 3, .18, .35, 2, 1, 3),
    'accelerating':(1.55, 6, 6, 4, .26, .36, 2, 2, 4),
    'fast':       (1.99, 6, 4, 3, .15, .40, 2, 1, 3),
    'low_flow':   (1.26, 3.4, 4, 3, .18, .42, 2, 1, 3),
    'shadows':    (1.41, 6, 13, 3, .18, .34, 3, 1, 4),
    'color':      (1.19, 6, 5, 9, .24, .34, 2, 1, 4),
    'afterimage': (1.48, 6, 5, 4, .69, .36, 2, 2, 3),
    'dim':        (1.18, 6, 4, 3, .18, .13, 2, 1, 3),
    'drift':      (1.35, 6, 4, 3, .28, .38, 12, 1, 4),
    'loss':       (1.11, 6, 4, 3, .24, .38, 2, 5, 3),
    'glints':     (1.38, 6, 5, 4, .25, .36, 2, 1, 24),
    'patchy':     (1.57, 7, 6, 5, .34, .37, 3, 2, 5),
}

def scene(name, rep):
    f,scale,light,color,m,floor,drift,gap,count = SCENES[name]
    # Apply shared stress increments to the nominal scene settings.
    # Moving foreground objects cover blocks of adjacent tiles while
    # illumination and chromatic motion continue behind them.
    gap += 6
    color += 3
    rng = np.random.default_rng([43782, list(SCENES).index(name), rep])
    u = rng.uniform
    t = np.arange(300)/30
    tau = 2*np.pi
    def osc(freq):
        return np.sin(tau*freq*t+u(0,tau))
    freq = f+.043*(rep-1)+.045*osc(.22)+(.54 if name=='accelerating' else .065)*(t/5-1)
    phase = tau*np.cumsum(freq)/30 + u(0,tau)
    p = (1+.08*osc(.24))*(np.sin(phase)+(.17+.035*rep)*np.sin(2*phase+u(-.65,.65))
                            +.065*np.sin(3*phase+u(-1,1)))+.04*osc(.28)
    p = (p-p.mean())/p.std()
    x,y = np.mgrid[-1:1:8j,-1:1:8j].reshape(2,-1)
    ref = np.zeros(64,bool)
    for j in range(0,8,2):
        for k in range(0,8,2):
            ref[8*j+k+rng.choice([0,1,8,9])] = True
    G = scale*(.9+.19*np.cos(3*x+rep)*np.sin(2*y)+u(-.26,.26,64))
    G[ref] = 0
    G[rng.choice(np.where(~ref)[0], 14 if name=='patchy' else 3,replace=False)] *= .04
    r = np.array([u(.22,.39),1.,u(.4,.56)])
    field = light*np.stack([osc(f+.12),osc(.36),osc(1.72),osc(.87),osc(f-.17),osc(.22)],1) @ np.array([x**0,x,y,x*y,x*x,y*y])
    local = drift*np.sin(t[:,None]*tau*u(.05,.24,64)+u(0,tau,64))
    z = color*(np.stack([osc(f+.21),osc(.51),osc(1.84)],1)@u(-1,1,(3,64))
               +np.sin(t[:,None]*tau*u(.8,2.4,64)+u(0,tau,64)))
    d = (field+local+p[:,None]*G+z*u(-1,1,64))[...,None]*r+z[...,None]*[1,0,-1]
    d += (38*osc(.43)+19*osc(f+.07))[:,None,None]
    lag = m*(.85+.15*osc(.31))
    lag[0] = 0
    for i in range(1,300):
        d[i] += lag[i]*(d[i-1]-d[i])
    rgb = u(floor,1.48*floor,(64,3))*np.exp(-d/1000)
    for _ in range(count):
        start = rng.integers(0,292)
        patch = rgb[start:start+rng.integers(2,9),rng.integers(64)]
        patch += u(.09,.32)*(u(.08,1,3)-patch)
    for _ in range(5):
        row, col = rng.integers(0, 6, size=2)
        sites = (8*row + col + np.arange(3)[:,None]*8 + np.arange(3)).ravel()
        start = rng.integers(0,210)
        stop = start + rng.integers(45,91)
        alpha = u(.15,.5)*np.hanning(stop-start)[:,None,None]
        rgb[start:stop,sites] += alpha*(u(.08,.8,3)-rgb[start:stop,sites])
    rgb += rng.normal(size=rgb.shape)*.00038*np.sqrt(rgb)
    rgb = (np.clip(np.rint(4095*rgb),1,4095)/4095).astype('f')
    for offset in (30,130,230):
        i = offset+rng.integers(45)
        rgb[i:i+gap] = np.nan
    return (rgb.reshape(300,8,8,3),ref.reshape(8,8),r,lag),G.reshape(8,8),p
