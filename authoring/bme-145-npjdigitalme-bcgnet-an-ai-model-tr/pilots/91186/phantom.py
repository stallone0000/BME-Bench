"""Instrumented mechanical sleep bench. SI time, dimensionless calibrated force."""
import numpy as np
from scipy import signal

# breathing, resting HR, modulation, stroke, snore, sway, bed vibration, electronic floor, load
PROFILES = [
 (.19, 58, 4, .68, .11, .75, .9, .027, .23),
 (.29, 79, 6, .56, .13, 1.1, 1., .029, .25),
 (.15, 63, 5, .72, .09, 1.6, .8, .023, .34),
 (.24, 90, 7, .56, .11, .8, 1.5, .032, .30),
 (.27, 70, 4, .44, .14, 1., 1.15, .04, .29),
 (.20, 73, 8, .65, .08, 1.5, 1.25, .033, .38),
 (.22, 54, 5, .53, .15, 1., 1.4, .028, .32),
 (.31, 84, 6, .70, .16, 1.3, 1.2, .037, .38),
 (.17, 69, 3, .56, .09, 1.2, 1.45, .043, .25),
 (.23, 76, 6, .48, .12, 1.7, 1.6, .034, .4),
 (.26, 61, 7, .61, .105, 1.8, 1.1, .03, .33),
 (.21, 81, 5, .52, .13, .9, 1.75, .038, .36),
]


def physiology(rng, i, seconds):
    rate, pulse, rsa, stroke, sound, *_ = PROFILES[i]
    u = rng.uniform
    t = np.arange(seconds*50)/50
    def wave(f):
        return np.sin(2*np.pi*f*t+u(0, 2*np.pi))
    def wander(step):
        a = np.arange(0, seconds+step, step)
        return np.interp(t, a, u(-1, 1, len(a)))
    def step(x):
        return .5 + .5*np.tanh(x/1.15)
    depression = np.zeros_like(t)
    surge = np.zeros_like(t)
    labels = np.zeros(seconds)
    for a in range(0, seconds-39, 50):
        left = a + rng.integers(7, 19)
        right = left + rng.integers(12, 22)
        depth = u(.54, .93)
        depression += depth*(step(t-left)-step(t-right))
        surge += depth*np.exp(-((t-right-2.)/3.6)**2)
        labels[left:right] = 1.
    phase = 2*np.pi*np.cumsum(rate+.022*wave(.014)+.012*wander(8))/50+u(0, 6)
    amp = (1+.14*wave(.017)+.13*wander(14))*(1-depression+.4*surge)
    v = amp*(np.sin(phase)+.076*np.sin(2*phase+.6))
    flow = np.gradient(v)*50/1.5
    bpm = pulse+4*wave(.012)+3*wander(6)+rsa*np.cos(phase-.7)*amp+12*surge-4*depression
    cycles = np.cumsum(bpm)/3000 + u(0, 1)
    beats = np.interp(np.arange(1, cycles[-1]), cycles, t)
    beats += rng.normal(0, .011, beats.size)
    beats = beats[(beats>=0)&(beats<seconds)]
    ibi = np.diff(beats)
    hr = 60/np.interp(np.arange(seconds*4)/4, beats[1:], ibi)
    # Ballistic I-J-K complex, slow amplitude/width variation and delayed reflection.
    high = np.arange(500*seconds)/500
    heart = np.zeros_like(high)
    widths = u(.014, .019)*(1+.085*wave(.019))
    strength = stroke*(1+.14*np.sin(phase)+.18*wander(9))
    for b in beats:
        idx = int(50*b)
        sl = slice(max(0, int(b*500)-115), int(b*500)+215)
        x = (high[sl]-b)/widths[idx]
        pulse_shape = (np.exp(-.5*x*x)-.4*np.exp(-.5*((x+3.1)/1.2)**2)
                       -.52*np.exp(-.5*((x-3.5)/1.4)**2)
                       +.16*np.exp(-.5*((x-8.8)/1.3)**2))
        heart[sl] += strength[idx]*pulse_shape
    # Inspiratory vibration with drifting fundamental and broadband component.
    carrier = u(56, 98)+6*wave(.08)+4*wander(2)
    phi = np.cumsum(np.interp(high, t, carrier))*(2*np.pi/500)
    envelope = sound*amp*np.maximum(0,np.cos(phase-.31))**1.5*(1+.64*wander(4))
    noise = signal.sosfilt(signal.butter(3, [42, 165], fs=500, btype='band', output='sos'),
                          rng.normal(size=len(high)))
    snore = np.interp(high, t, envelope)*(np.sin(phi)+.32*np.sin(1.87*phi)+.66*noise)
    z = np.interp(np.arange(seconds*4)/4, t, v)
    clean = dict(heartbeat=hr, breath=(z-z.mean())/z.std(), breath_bandpass=flow[::25],
                 heartbeat_bandpass=signal.resample_poly(heart, 1, 10),
                 snore_bandpass=signal.resample_poly(snore, 4, 5))
    return clean, labels, np.interp(high,t,flow)+heart+snore


def case(seed, i, j, seconds=300):
    rng = np.random.default_rng([seed, i, j])
    clean, lab, src = physiology(rng, i, seconds)
    *_, sway, vib, floor, travel = PROFILES[i]
    t = np.arange(len(src))/500
    u = rng.uniform
    def sin(f):
        return np.sin(2*np.pi*f*t+u(0, 6.28))
    # Deflection monitor and two settling transitions.
    load = travel*(.7*sin(.011)+.26*sin(.047))
    for k in (1,2):
        load += travel*.42*(-1)**k*np.tanh((t-seconds*k/3-u(-9,9))/1.3)
    pressure = np.clip(1+load, .53, 1.5)
    # Armature motion shared with unloaded reference film.
    drive = sway*(.34*sin(u(.16,.29))+.32*sin(u(.095,.17)))
    drive += vib*(.12*sin(u(6,15))+.06*sin(u(48,95)))
    rattling = np.ones_like(t)
    for a in np.arange(8,seconds-5,17):
        c = a+u(-4,4)
        win = slice(max(0,int((c-4)*500)),int((c+4)*500))
        x = t[win]-c
        rattling[win] += u(2,7)*np.exp(-(x/.76)**2)
        drive[win] += sway*u(1,3)*np.exp(-(x/1.17)**2)*np.sin(2*np.pi*u(.31,1.1)*x)
    drive += vib*rattling*(.082*rng.normal(size=len(t))+.12*sin(u(2,4)))
    # Load-dependent FIR path with delayed, polarity-changing echoes.
    path = np.zeros_like(t)
    for delay, coef, slope in [(0,.78,.72),(rng.integers(2,6),-.38,-.45),
                               (rng.integers(7,13),.47,.72),(rng.integers(14,20),.27,.42)]:
        path += (coef*u(.81,1.19)+slope*(pressure-1))*np.pad(drive,(delay,0))[:len(t)]
    drift = .32*sin(u(.018,.052))+.14*sin(.034)
    pad = src*pressure+path+drift+floor*rng.normal(size=len(t))
    ref = drive+.009*rng.normal(size=len(t))
    obs = dict(pad=pad, witness=ref, preload=pressure[::125])
    return {k:x.astype('f') for k,x in obs.items()}, clean, lab
