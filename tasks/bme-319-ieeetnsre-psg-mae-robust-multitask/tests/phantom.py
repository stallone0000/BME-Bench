"""Independent 30 s trials. Coordinates in seconds except the coupling taps."""
import numpy as np
import torch
from model.masks import generate_masks

T = np.arange(3000) * .01
F = np.fft.rfftfreq(T.size, .01)
TAU = 2*np.pi
# state, respiratory attenuation, arousal, rocking, reference rolloff,
# pickup, modulation rate, contact step, channel noise
PROFILES = (
    (0, .98, .3, .4, 40, 1.2, .25, .10, .06),
    (1, .61, .6, .9, 27, 1.4, .34, .17, .08),
    (2, .10, .9, .5, 35, 1.6, .40, .24, .06),
    (3, .85, .2, .7, 23, 1.3, .21, .21, .05),
    (4, .16, .6, .8, 32, 1.1, .30, .32, .07),
    (4, .91, .1, .3, 18, 1.8, .29, .12, .05),
    (3, .12, .7, .6, 30, 1.8, .47, .26, .08),
    (2, .87, .9, .8, 19, 1.5, .32, .30, .06),
    (0, .76, .4, .9, 31, 1.9, .54, .15, .07),
    (1, .17, .8, .4, 21, 1.2, .42, .23, .05),
    (2, .29, .4, .8, 37, 1.7, .27, .34, .09),
    (4, .48, .5, .7, 26, 1.5, .46, .20, .06),
)


def standard(y):
    return (y - y.mean()) / y.std()


def trial(r, profile):
    state, floor, alert, rocking, roll, pickup, speed, step, noise = profile
    u = r.uniform

    def band(lo, hi, slope=0):
        z = np.fft.rfft(r.standard_normal(3000))
        return standard(np.fft.irfft(z*((F >= lo) & (F <= hi))/(F+1)**slope))

    def bump(c, width):
        return np.exp(-.5*((T-c)/width)**2)

    def wave(hz):
        return np.sin(TAU*hz*T + u(0, TAU))

    start = u(4, 10)
    end = start + u(10, 15)
    effort = 1 - (1-floor)*.5*(np.tanh((T-start)*2)-np.tanh((T-end)*2))
    burst = alert*bump(end+.8, u(.45, 1.35))
    phase = TAU*u(.17, .34)*T + u(0, TAU) + .28*wave(.079)
    flow = effort*(1 + .14*wave(.1) + burst)*(np.sin(phase)+.22*np.sin(2*phase+.5))
    flow += .035*band(.2, 3)
    eye = .38*band(.3, 3.2, 1)
    for _ in range([5, 3, 1, 1, 10][state]):
        c = u(1, 29)
        eye += u(.9, 2.5)*(bump(c, .16)-bump(c+.34, .21))
    chin = (.6 + .13*wave(.14) + [1, 2, 2, 2, 4][state]*burst)*band(16, 38)
    slow = [.2, .6, .85, 2.3, .5][state]*band(.55, 3.8, .7)
    theta = band(4, 7.5)*[.35, .92, .65, .44, .9][state]
    alpha = band(8, 11.7)*[1.5, .55, .3, .27, .4][state]
    spindle = sum(bump(u(1, 29), .41) for _ in range([1,1,6,3,1][state]))
    shared = slow + theta + alpha + 1.4*spindle*band(12, 15) + burst*band(15, 29)
    scalp = [shared + .55*band(.6, 30, .65) + eye*u(.12, .29) for _ in range(2)]
    clean = np.array([standard(x) for x in (*scalp, eye+.09*shared, chin, flow)])
    clean -= np.median(clean, axis=1, keepdims=True)
    # One broadband pickup monitor per front end. Mechanical excitation,
    # heartbeat and contact transients coexist with electrical interference.
    monitor = []
    obs = []
    pulse = sum(bump(c+u(-.05, .05), .036) for c in np.arange(.6, 30, u(.61, 1.05)))
    motion = rocking*band(.4, 5) + .45*standard(pulse)
    for _ in range(2):
        w = band(.15, 49)*.40 + motion + band(1, roll)*(.7+1.6*bump(u(2,28), 1))
        w += .32*wave(u(12, 25))
        w = standard(w)
        monitor.append(w)
        taps = np.arange(-3, 9)
        h = r.normal(size=12)*np.exp(-abs(taps-u(-1, 5))/2.1)
        h = r.choice([-1., 1.], (5,1))*h
        delayed = np.lib.stride_tricks.sliding_window_view(np.pad(w,(8,3)),12)[:,::-1]
        pickup_wave = np.stack([np.einsum('tk,k->t', delayed, row) for row in h])
        pickup_wave *= pickup*u(.65,1.35,(5,1))/pickup_wave.std(axis=1,keepdims=True)
        envelope = (1 + u(.25,.44)*wave(u(.7,1.25)*speed)
                    + .16*wave(u(.05,.16)) + step*np.tanh((T-u(5,25))*12))
        obs.append(clean + pickup_wave*envelope + noise*r.normal(size=clean.shape))
    while True:
        mask = torch.stack(generate_masks(5,3000))
        if mask[:, :, ::300].sum(-1).min() >= 2:
            break
    return (torch.tensor(np.stack(obs),dtype=torch.float32)*mask, mask,
            torch.tensor(np.stack(monitor),dtype=torch.float32), torch.tensor(clean,dtype=torch.float32))


def generate(seed, idx, count):
    ss = np.random.SeedSequence([seed, idx])
    torch.manual_seed(int(ss.generate_state(1)[0]))
    trials = [trial(np.random.default_rng(s), PROFILES[idx]) for s in ss.spawn(count)]
    return [torch.stack(items) for items in zip(*trials)]
