import numpy as np
from scipy.ndimage import gaussian_filter1d

# drift, muscle, lead contact loss, displacement transients, beat variation,
# mains, per-channel gain, report angle offset, width bias
profiles = [
 (.26,.030,1,3,.07,.03,.06, 18,  6),
 (.09,.062,1,2,.08,.03,.05,-23, -5),
 (.12,.038,6,2,.06,.02,.06, 15, -8),
 (.13,.033,1,9,.07,.04,.04,-18,  7),
 (.12,.034,2,2,.16,.02,.05, 25,  5),
 (.13,.045,2,3,.08,.17,.05,-14, -9),
 (.16,.041,2,4,.09,.04,.072, 22, -6),
 (.25,.051,3,4,.08,.05,.05,-20,  7),
 (.13,.054,4,5,.12,.02,.05, 19, -7),
 (.19,.042,3,6,.10,.10,.056,-24, -4),
 (.16,.058,3,4,.12,.05,.052, 18,  8),
 (.22,.048,4,5,.11,.09,.055,-19,  6)]
N, B, S = 144, 10, 54
lead = np.array([[1,0],[.5,.8660254],[-.5,.8660254],[-.75,-.4330127],
                 [.75,-.4330127],[0,.8660254]])


def simulate(seed, site):
    rng = np.random.default_rng([seed, site])
    u, g = rng.uniform, rng.normal
    drift, emg, drop, pop, var, hum, gain, bias, wb = profiles[site]
    # Stratify the two morphology fields in each cohort.
    pairs = np.concatenate([rng.permutation(np.arange(k) % 9) for k in (S, N-S)])
    axis, block = pairs // 3, pairs % 3
    theta = u([-74,-28,91], [-31,88,148], (N,3))[np.arange(N),axis]
    duration = np.where(block == 0, u(82,116,N), u(121,160,N))
    ma = np.digitize(theta + bias + g(0,22,N), [-30,90])
    mb = np.where(duration + wb + g(0,15,N) < 120, 0,
                  np.where(block == 0, rng.integers(1,3,N), block))
    flip = u(size=N) < .13
    mb = np.where(flip & (mb>0), 3-mb, mb)
    labels = np.stack([axis, block], 1)
    vendor = np.stack([ma, mb], 1)
    rr = u(186,227,(N,1))
    marks = np.rint(u(155,255,(N,1)) + rr*np.arange(B) + g(0,5,(N,B))).astype(int)
    marks = np.clip(marks, 100, 2370)
    t = np.arange(-60,96)[None,None,:] * 4.
    def person(lo,hi):
        return u(lo,hi,(N,1,1))
    def beat(sd):
        return g(0,sd,(N,B,1))
    def wave(center, width):
        return np.exp(-.5*((t-center)/width)**2)
    d = duration[:,None,None] * (1+beat(.052))
    scale = person(.72,1.36) * (1+beat(var))
    q = -.20 * wave(-.265*d,.077*d)
    r = wave(0,.118*d)
    s = wave(.254*d,.095*d)
    late = wave(.392*d,.091*d)
    p = person(.07,.16)*wave(person(-180,-136)+beat(6),person(18,27))
    tw = person(.18,.38)*(1+beat(var))*wave(person(230,282)+beat(12),person(41,58))
    phi = np.deg2rad(theta[:,None,None] + beat(6))
    net = (q + r - person(.12,.31)*s) * scale
    side = (q + .48*s - .28*r)*person(-.88,.88)*scale
    vx = np.cos(phi)*net - np.sin(phi)*side + .55*p + .65*tw
    vy = np.sin(phi)*net + np.cos(phi)*side + .85*p + .68*tw
    chest = []
    transition = person(2.2,3.8)
    for j in range(6):
        mix = 1/(1+np.exp(transition-j-.5))
        sign = np.where(block[:,None,None]==1, 1, -1)
        tail = (block[:,None,None]!=0)*sign*(1-2*mix)*person(.45,.92)
        chest.append(scale*((.24+mix)*r + mix*q - (1.09-mix)*s + tail*late)
                     + p*(.3+mix) + tw*(.45+mix-tail))
    clean = np.concatenate([(lead[:,0,None]*vx[:,:,None]+lead[:,1,None]*vy[:,:,None]),
                            np.stack(chest,2)],2).astype('f')
    raw = np.zeros((N,12,2500),'f')
    rows = np.arange(N)
    raw.transpose(0,2,1)[rows[:,None,None],marks[:,:,None]+np.arange(-60,96)] = clean.transpose(0,1,3,2)
    raw *= 1+g(0,gain,(N,12,1)).clip(-.32,.32)
    clock = np.arange(2500)/250
    for start in range(0,N,12):
        a = raw[start:start+12]
        shape = (12,12,1)
        a += drift*np.sin(2*np.pi*u(.12,.54,shape)*clock+u(0,6.28,shape))
        a += hum*np.sin(2*np.pi*(rng.choice([50,60], (12,1,1))+g(0,.09,shape))*clock+u(0,6.28,shape))
        noise = g(size=a.shape)
        a += emg*(noise+.55*gaussian_filter1d(noise,1.4))*(1+.48*np.sin(12*clock+u(0,6.28,shape)))
        for x in a:
            for _ in range(pop):
                i,j = rng.integers(12),rng.integers(2260)
                length = rng.integers(40,230)
                x[i,j:j+length] += u(-.85,.85)*np.hanning(length)
            for _ in range(drop):
                i,j = rng.integers(12),rng.integers(2150)
                x[i,j:j+rng.integers(60,340)] = 0
    return raw, marks, clean[S:].copy(), labels, vendor
