"""Sampled peripheral pulse, optomechanical coupling and an invocation ledger."""
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, sosfiltfilt

# Rate offset, respiratory modulation, time drift, contact load, quadratic load,
# movement frequency, transient strength, electronics noise, gaps, notch change.
REGIMES = [
    (-16, .065, .06, .57, .10, 1.25, .6, .060, 3, .06),
    ( 12, .035, .09, .48, .16, 2.50, .8, .045, 4,-.03),
    ( -7, .025, .12, .60, .14, 2.10, .5, .040, 6, .00),
    (  4, .045, .04, .42, .23, 1.05, .7, .050, 3, .04),
    (-12, .050, .08, .45, .12, 3.30,1.4, .065, 5, .03),
    (  6, .080, .06, .51, .10, 1.70, .8, .045, 2,-.04),
    (  2, .040, .10, .40, .12, 2.85, .6, .090, 4, .02),
    ( -4, .055, .09, .63, .16, 1.40, .8, .055,10,-.01),
    (  9, .035, .06, .68, .15, 2.35, .7, .050, 5,-.03),
    (-10, .045, .07, .55, .18,  .85,1.1, .055, 6, .08),
]
N = 3000
t = np.arange(N)/100
bp = butter(3, [.01,.16], btype="band")
def unit(x):
    return (x-x.mean())/x.std()


def record(r, regime, group, subject):
    offset, rsa, drift, motion, nonlinear, freq, burst, noise, gaps, change = REGIMES[regime]
    def osc(f):
        return np.cos(2*np.pi*f*t+r.uniform(-np.pi,np.pi))
    def smooth(f):
        return unit(sosfiltfilt(butter(3, f, fs=100, output='sos'),r.standard_normal(N),padlen=250))
    resp = osc(r.uniform(.18,.33))
    bpm = [139,133,117,104][group]+offset+subject[0]+r.uniform(-6,6)
    rate = bpm*(1 + rsa*resp + drift*osc(.028) + .014*smooth(.55))
    phase = np.cumsum(np.clip(rate,68,166)/6000)+r.random()
    # Periodized systolic and delayed reflected components with a closure dip
    def pulse(mu,width):
        return sum(np.exp(-.5*((phase%1-mu+k)/width)**2) for k in (-1,0,1))
    w = subject[1]+r.uniform(-.008,.008)
    refl = [.135,.17,.31,.37][group]+change+r.uniform(-.055,.055)
    delay = subject[2]+r.uniform(-.03,.03)+.01*resp
    perfusion = 1+.12*resp+.08*osc(.051)
    clean = perfusion*(pulse(.19,w)+.35*pulse(.29,.173)
                       +refl*pulse(.19+delay,.085)-.30*refl*pulse(.09+delay,.043))
    truth = filtfilt(*bp,clean)
    loc = find_peaks(unit(truth),distance=33,prominence=.4)[0]
    peaks = loc[(loc>=150)&(loc<2850)]
    ref = []
    for j in range(2):
        carrier = osc(freq*r.uniform(.88,1.12))
        envelope = .8+.35*osc(r.uniform(.04,.2))
        envelope += burst*np.exp(-.5*((t-r.uniform(4,26))/r.uniform(.5,1.7))**2)
        ref.append(unit(.55*smooth(7)+.35*smooth(2)+carrier*envelope))
    x,y = ref
    load = np.zeros(N)
    for i,channel in enumerate((x,y,x*x,y*y,x*y)):
        k = r.integers(0,8)
        delayed = channel[np.maximum(np.arange(N)-k,0)]
        gain = r.choice([-1,1])*r.uniform(.5,1.05)
        coeff = gain*(1+r.uniform(-.6,.6)*(t-15)/15+.13*osc(r.uniform(.027,.052)))
        load += (motion if i<2 else nonlinear)*coeff*(delayed-delayed.mean())
    observed = clean + load + .47*resp + .3*osc(.085)+noise*r.normal(size=N)
    for i in range(gaps):
        k = r.integers(80,N-100)
        observed[k:k+r.integers(3,12)] = np.nan
    return np.array([observed,x,y]).T.copy(), (truth,peaks)


def admission(seed, regime, number, count=6):
    r = np.random.default_rng([seed,regime,number])
    subject = (r.uniform(-5,5),r.uniform(.072,.102),r.uniform(.305,.39))
    keys = iter(r.permutation(4*count+4).tolist())
    events, inputs, target = {}, {}, {}
    def add(sec,grade,label,kind="alert"):
        key = next(keys)
        events[key] = (pd.Timestamp("2000-01-04",tz="UTC")+pd.Timedelta(seconds=sec),
                       grade,label,kind)
        return key
    for g in range(4):
        for i in range(count):
            k = add([i*810,-21600+i*1640,-21601-i*1010,-86400+i*60][g],
                    4 if not g else 3,["Change Ablett score",r.choice(["No Idea","False Alert"]),
                                       "False Alert",None][g],"stable" if g==3 else "alert")
            inputs[k],target[k] = record(r,regime,g,subject)
    add(-40000,3,"Probe noise")
    add(-40100,3,None)
    add(-40299,3,None,"stable")
    add(21600,3,"False Alert")
    log = pd.DataFrame.from_dict(events,orient="index",
                                 columns=["alert_dt","current_ablett","possible_reason","kind"])
    return log.sort_index(), inputs, target


def fragments(log,seed,i,j):
    r = np.random.default_rng([seed,i,j,71])
    rows = []
    for k,e in log.iterrows():
        tick = int(e.alert_dt.timestamp())
        rows.append((k,'open',0,tick,e.kind,None,None))
        rev = int(r.integers(2,10))
        if r.random()<.7:
            rows.append((k,'review',1,None,None,int(r.choice([3,4])),r.choice(
                ['False Alert','Change Ablett score','No Idea'])))
        rows.append((k,'review',rev,None,None,e.current_ablett,e.possible_reason))
        if r.random()<.2:
            rows.append(rows[-1])
    r.shuffle(rows)
    return pd.DataFrame(rows,columns=['event','field','revision','second','kind','grade','reason'])
