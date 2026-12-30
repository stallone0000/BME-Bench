import numpy as np

names = ['wander','acceleration','red_dropout','infrared_rescue','glare',
         'stagger','occlusion','fast_flow','slow_flow','heterogeneous',
         'interference','combined','clock_drift','regional_shadow',
         'rapid_modulation','mixed_visibility']


def phantom(j, r):
    rng = np.random.default_rng([382401, j, r])
    u, normal = rng.uniform, rng.normal
    t = np.arange(160)/30
    x = t - 2.65
    base = (155 if j == 7 else 65 if j == 8 else 82 + 18*r) + u(-4,4)
    slope = (-1)**(r+j) * (6 if j == 1 else u(.4,2.3))
    w = 2*np.pi*u(.16,.234)
    phase = u(-np.pi,np.pi)
    amp = u(3,7) if j != 8 else 3
    rate = base + slope*x + amp*np.sin(w*x+phase)
    if j >= 12:
        # Secondary modulation with independent phase and noncommensurate period.
        omega = 2*np.pi*u(.31,.42)
        offset = u(-np.pi,np.pi)
        depth = u(4,6) if j == 14 else u(1.5,3.5)
        rate += depth*np.sin(omega*x+offset)
    delay = rng.permutation([-.036,-.014,.014,.036])*u(.72,1.16)
    s = x[:,None]-delay
    theta = 2*np.pi/60*(base*s+.5*slope*s*s-amp/w*np.cos(w*s+phase))+u(0,6)
    if j >= 12:
        theta -= 2*np.pi/60*depth/omega*np.cos(omega*s+offset)
    gain = rng.permutation([.69,.84,.98,1.12])
    envelope = gain*(1+.075*np.sin(1.37*s+phase)+s*u(-.021,.021,4))
    q = envelope*(np.sin(theta)+u(.13,.27,4)*np.sin(2*theta+u(-2,2,4))
                  +u(.04,.105,4)*np.sin(3*theta+u(-2,2,4)))
    y, a = np.indices((16,16))
    zone = rng.permutation(4)[(a>=8+np.rint(np.sin(y))).astype(int)+2*(y>=8)]
    flat = u(.28,.68,(16,16,4))
    sens = u(.57,1.43,flat.shape)*[2.6,5.,1.8,3.6]
    modes = np.zeros(flat.shape+(6,))
    for k, channels in enumerate((slice(0,3),slice(3,4))):
        for l,g in enumerate([np.ones_like(a), (a-7.5)/8, (y-7.5)/8]):
            modes[:,:,channels,3*k+l] = g[...,None]*u(.8,1.2,4)[channels]
    i = np.arange(160)
    centers = i[None,:]+np.array([-.42,.51])[:,None]+.23*np.sin(t*2+np.arange(2)[:,None])
    width = [.83,1.01] if j in (5,11) else [.54,.64]
    if j in (12,15):
        centers += .38*np.sin(3*t+u(0,6,(2,1)))
        width = .75+.2*np.cos(2.4*t+u(0,6,(2,1)))
    shutter = np.exp(-.5*((centers[:,:,None]-i)/np.asarray(width).reshape(2,-1,1))**2)
    shutter /= shutter.sum(-1,keepdims=True)
    L = normal(size=(160,6))*1.6 + (12 if j==10 else 4)*np.sin(
        2*np.pi*base/60*t[:,None]+u(-3,3,6))
    density = L @ modes.reshape(-1,6).T
    density = density.reshape(160,16,16,4)
    for c in range(4):
        density[...,c] += (shutter[int(c==3)]@q)[:,zone]*sens[...,c]
    sigma = u(.55,1.45,density.shape)*(.52+.19*r)
    sigma *= (1+.26*np.cos(t[:,None,None,None]*2.3+u(0,6,4)))
    if j == 9:
        sigma *= np.exp(normal(0,.8,flat.shape)).clip(.25,4)
    density += sigma*normal(size=density.shape)
    for _ in range(4 if j in (4,11) else 1):
        k,h,b,c = rng.integers([0,0,0,0],[137,12,12,4])
        density[k:k+23,h:h+5,b:b+5,c] -= u(9,27)
    bad = rng.random(density.shape)<.012
    density[bad] += normal(0,18,bad.sum())
    missing = rng.random(density.shape)<(.23 if j in (6,11) else .07)
    if j == 2:
        missing[12:142,:,:,0] = True
        missing[50:78,:,:,3] = True
    if j == 3:
        missing[39:84,:,:,:3] = True
    if j in (6,11):
        missing[44:47] = missing[104:106] = True
        missing[82:96,3:10] = True
    if j in (13,15):
        # One vascular bed passes under an opaque moving obstruction.
        for bed in range(4):
            start = 12+bed*33+r
            missing[start:start+15,zone==bed,:3] = True
            missing[start+5:start+10,zone==bed,3] = True
    video = flat*np.exp(-density/1000)
    video[missing] = sigma[missing] = 0
    assert np.all((video>=0)&(video<1)) and np.max(abs(q))<3
    assert rate.min()>40 and rate.max()<200
    return dict(video=video,flat=flat,sigma=sigma,zone=zone,shutter=shutter,
                modes=modes,sensitivity=sens), q, rate[20:140]
