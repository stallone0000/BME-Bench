import numpy as np
from scipy.signal import lfilter

# response scale, delay excursion, correlated alpha, blink, electrode pop,
# missed flips, competing fixation, gain modulation, spatial drift
PROFILES = [
    (.86,1.2,.8,.3,.6,.02,.35,.21,.05),
    (.83,2.3,.6,.5,.5,.01,.40,.26,.04),
    (.93,1.7,1.7,.4,.4,.02,.33,.25,.06),
    (.92,1.6,.7,1.6,.3,.03,.43,.27,.05),
    (.99,1.5,.6,.4,2.,.02,.45,.21,.05),
    (.86,1.7,.7,.4,.4,.13,.35,.21,.06),
    (1.,1.5,.7,.4,.5,.02,.86,.22,.04),
    (.95,1.3,.9,.4,.5,.02,.44,.48,.05),
    (.93,1.8,.6,.4,.6,.02,.33,.24,.16),
    (.97,2.1,1.3,.7,.6,.07,.54,.22,.07),
    (.94,1.6,.9,1.,1.3,.03,.43,.34,.05),
    (1.,2.,.8,.4,.8,.05,.67,.33,.1),
]
N = 504
T = np.arange(N)
def session(seed, r, board, count=24):
    g = np.random.default_rng(seed)
    norm, un = g.standard_normal, g.uniform
    strength, jitter, alpha, eyes, pops, drops, lure, fade, drift = PROFILES[r]
    top = np.array([-.24,-.08,-.09,.65,.86,1.,.88,.58])+norm(8)*.12
    top /= np.linalg.norm(top)
    second = np.array([.05,.3,-.27,.36,.65,.14,-.7,-.16])+norm(8)*.1
    second /= np.linalg.norm(second)
    lateral = norm(8)
    lateral /= np.linalg.norm(lateral)
    phase = un(-.6,.6)
    center = un(10,14)
    omega = un(.78,1.32)
    def impulse(shift):
        t = np.arange(31)-center-shift
        carrier = np.cos(omega*t+phase)*np.exp(-.5*(t/2.65)**2)
        late = np.sin(.77*(t-4))*np.exp(-.5*((t-4)/3)**2)
        transient = np.cos(.94*(t-2))*np.exp(-.5*((t-2)/2.7)**2)
        return np.stack([carrier,late,transient])
    weights = np.array([top,.48*second,.57*(top-.55*second)])
    def evoke(row, shift, w):
        x = np.zeros(N)
        x[::2] = row.astype(float)*2-1
        transition = np.zeros(N)
        transition[2::2] = np.abs(np.diff(x[::2]))-1
        a,b,c = impulse(shift)
        return np.stack([np.convolve(x,a)[:N],np.convolve(x,b)[:N],
                         np.convolve(transition,c)[:N]],axis=1) @ w
    base = board.run(board.sequences,4.2,np.arange(252))
    scale = .45*strength/np.sqrt(np.mean([np.sum(evoke(row,0,weights)**2,1).mean() for row in base[:8]]))
    mix = norm((4,8))
    mix /= np.linalg.norm(mix,axis=1)[:,None]
    rhythm = top+.45*lateral
    offset = un(0,6)
    lapses = np.random.default_rng(seed.spawn(1)[0]).choice(count,3,replace=False)
    for j in range(-10,count):
        online = j>=0
        target = int(g.integers(63))
        f = base.copy()
        held = np.where(un(size=251)<drops)[0]
        f[:,held+1] = base[:,held]
        theta = j*.24+offset
        shift = jitter*(.68*np.sin(theta)+.55*un(-1,1)) if online else .15*norm()
        gain = 1+fade*(.72*np.cos(theta*1.33)+.58*un(-1,1)) if online else 1+.08*norm()
        if j in lapses:
            gain *= .35
        w = weights.copy()
        if online:
            w[0] += drift*np.cos(theta)*norm(8)
        wanted = scale*gain*evoke(f[target],shift,w)
        other = (target+int(g.choice([1,-1,9,-9])))%63
        competitor = scale*lure*un(.4,1.1)*evoke(f[other],shift+un(-1,1),weights)
        competitor *= (.65+.35*np.cos(T*un(.006,.018)))[:,None]
        noise = norm((N,8)) + .64*norm((N,4))@mix
        noise = lfilter([.82],[1,-.55],noise,axis=0)
        hz = un(8,12)
        noise += alpha*np.sin(T[:,None]*(hz*np.pi/60)+un(0,6))*rhythm
        noise += .85*norm((N,1))
        for _ in range(g.poisson(eyes)):
            pulse = np.exp(-.5*((T-un(0,N))/un(3,10))**2)
            noise += pulse[:,None]*un(12,45)*(np.array([1,.44,.45,.21,.11,.12,.12,.07])+.06*norm(8))
        for _ in range(g.poisson(pops)):
            k = g.integers(8)
            i = g.integers(N-36)
            noise[i:i+36,k] += un(5,24)*norm(36)*np.hanning(36)
        yield f, (wanted+competitor+noise), target, wanted
