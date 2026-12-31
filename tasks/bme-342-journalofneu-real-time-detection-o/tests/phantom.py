import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter
from local.features import front_end

# log-amplitude, motion, gain wander, spike count, speech dips, line, blanking
PROFILES = [
    (.80,.48,.17,12,.22,.5,2),   # mixed recruitment
    (.64,.42,.12,12,.19,.5,2),   # weak articulation
    (.79,.85,.14, 8,.18,.7,1),   # competing limb activity
    (.78,.50,.31,12,.21,.6,1),   # contact drift
    (.81,.48,.15,65,.22,.5,2),   # pops
    (.84,.55,.13,14,.55,.6,2),   # intermittent response
    (.80,.50,.12,18,.23,3.,2),   # harmonic interference
    (.78,.57,.14,10,.23,.7,9),   # telemetry loss
    (.71,.72,.15,22,.24,.8,3),   # low contrast with movement
    (.83,.65,.23,32,.32,.8,2),   # compound instability
    (.73,.52,.18,15,.36,1.,4),   # breathy
    (.82,.73,.16,40,.28,1.8,5),  # transient-rich
]
WIDTH = 400


def session(seed, regime, replicate):
    rng = np.random.default_rng([seed, regime, replicate])
    amp, motion, wander, pops, dips, line, blocks = PROFILES[regime]
    order = np.r_[rng.permutation(8), rng.permutation(8)+8]
    focal = order[[0,1,2,8,9,10]]
    other = order[[3,4,5,11,12,13]]
    strength = rng.uniform(.88,1.12,6)
    resting = rng.uniform(.85,1.15,16)

    def synth(ntrial, online):
        n = ntrial * WIDTH
        y = np.zeros(n, np.uint8)
        stop = np.zeros(n, np.uint8)
        t = np.arange(n)[:,None]
        gain = np.zeros((n,16))
        # Slow global impedance, independent contact trajectories, changed day.
        gain += rng.uniform(-.12,.12) * online
        gain += wander*np.sin(t*rng.uniform(.0006,.0024,16)+rng.uniform(0,6.28,16))
        gain += .065*np.sin(t*rng.uniform(.005,.018,16)+rng.uniform(0,6.28,16))
        for trial in range(ntrial):
            lo = WIDTH*trial
            if rng.random() > .12:
                a = lo + rng.integers(55,205)
                b = a + rng.integers(74,161)
                y[a:b] = 1
                i,j = a-rng.integers(4,21), b-rng.integers(2,19)
                pulse = rng.uniform(.84,1.16)*amp*strength*rng.uniform(.79,1.21,6)
                env = 1 + .13*np.sin(np.arange(j-i)*rng.uniform(.15,.36))
                d = rng.integers(15,j-i-20)
                env[d:d+rng.integers(7,26)] *= 1-dips
                gain[i:j,focal] += env[:,None]*pulse
            # Non-vocal movements and broadband interference can overlap words.
            for k in range(2):
                i = lo+rng.integers(0,317)
                j = i + rng.integers(18,83)
                which = rng.integers(5)
                if which < 2:
                    ch = focal[3*which:3*which+3]
                elif which < 4:
                    ch = rng.choice(other,4,replace=False)
                else:
                    ch = np.arange(16)
                if which < 2:
                    # Independent nonvocal recruitment on the same contacts.
                    gain[i:j,ch] += (.20 + .17*online)
                gain[i:j,ch] += motion*rng.uniform(.65,1.15)*(1 if which < 4 else .68)
        gain = gaussian_filter1d(gain, 2, axis=0)
        # Stochastic broadband local activity superposed on red background.
        ns = 10*n
        x = rng.normal(size=(ns,16))*np.repeat(resting*np.exp(gain),10,axis=0)
        x += lfilter([.32],[1,-.977],rng.normal(size=x.shape),axis=0)
        s = np.arange(ns)[:,None]*.001
        x += np.sin(2*np.pi*60*s)*rng.uniform(2,4,16)
        x += line*np.sin(2*np.pi*rng.uniform(119,121)*s+rng.uniform(-.5,.5,16))
        x += np.repeat(rng.normal(size=(ns,2)),8,axis=1)
        for _ in range(pops):
            i = rng.integers(ns-12)
            x[i:i+12,rng.integers(16)] += rng.uniform(8,42)*np.exp(-np.arange(12)/3)
        if online:
            for _ in range(blocks):
                i = rng.integers(n-24)
                j = i+rng.integers(4,23)
                stop[i:j] = 1
                x[10*i:10*j] = 0
        return x, y, stop

    raw, teach, _ = synth(18, False)
    cal = front_end().extract_features(raw)
    stats = cal.mean(0), cal.std(0)
    cal = (cal-stats[0])/stats[1]
    raw, target, inhibit = synth(32, True)
    stream = front_end(stats).extract_features(raw)
    return cal, teach, stream, target, inhibit
