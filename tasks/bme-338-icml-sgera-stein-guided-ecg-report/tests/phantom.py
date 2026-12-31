"""Beat-locked independent-lead panels. All amplitudes in mV."""
import numpy as np

# drift, EMG, motion fraction, lead fail, trigger SD, report noise,
# missing, offset magnitude, twin spacing, phenotype shift, extra mains
SITES = [
    (.15,.038,.08,.03,3,.28,.15,.28,.37, 0,.025),
    (.40,.037,.10,.04,4,.26,.13,.30,.35, 1,.030),
    (.14,.082,.08,.02,3,.26,.15,.26,.37, 2,.040),
    (.19,.043,.26,.03,4,.25,.12,.32,.40, 3,.025),
    (.13,.048,.09,.13,3,.27,.14,.31,.39, 4,.025),
    (.20,.040,.07,.04,8,.28,.13,.28,.38, 5,.035),
    (.16,.038,.09,.03,4,.32,.16,.33,.36, 6,.030),
    (.23,.041,.12,.05,4,.25,.22,.32,.39, 7,.020),
    (.18,.044,.08,.03,4,.29,.14,.55,.35, 8,.035),
    (.18,.043,.12,.05,4,.26,.13,.27,.23, 9,.030),
    (.25,.043,.09,.04,5,.26,.14,.32,.39,10,.105),
    (.29,.058,.17,.06,5,.25,.13,.29,.42,11,.050),
]
N = 64
COUNT = 30
MID = np.array([164,82,276,38,.26,.015])
UNIT = np.array([32,15,34,32,.13,.079])
LOW = np.array([98,54,205,-42,-.12,-.16])
HIGH = np.array([232,119,352,122,.56,.20])


def generate(seed, site, rep):
    drift, emg, motion, bad, jitter, noise, hole, bias, gap, shift, line = SITES[site]
    rng = np.random.default_rng([seed, site, rep])
    rand = rng.random
    def z(*shape):
        return rng.standard_normal(shape, dtype=np.float32)
    n, b, l = N, 7, 8
    group = z(n//2, 6)
    group[:,2] += .28*group[:,1]
    group[:,4] -= .25*group[:,5]
    group[:,shift%6] += .58 if shift<6 else -.58
    truth = group.repeat(2,0) + gap*z(n,6)
    truth = ((MID+UNIT*truth).clip(LOW,HIGH)-MID)/UNIT
    truth = truth[rng.permutation(n)]
    # Shared reporting calibration plus row errors and coarse rounding.
    report = truth + noise*z(n,6) + rng.uniform(-bias,bias,6)
    report += (rand((n,6)) < .035)*z(n,6)*.72
    report = np.round(report*5)/5
    mask = rand((n,6)) < hole
    for row in mask:
        if row.sum()>3:
            row[rng.choice(np.flatnonzero(row),row.sum()-3,False)] = False
    report[mask] = np.nan
    order = rng.permutation(n)
    p,q,t,axis,amp,st = (MID+UNIT*truth).T.astype('f')[:,:,None,None,None]
    time = np.arange(-320,480,4,dtype='f')
    r = jitter*z(n,b,1,1)
    u = time-r
    def bump(center, width):
        return np.exp(-.5*((u-center)/width)**2)
    def pattern(x):
        return np.asarray(x,dtype='f')[None,None,:,None]
    def scatter(a):
        return 1+a*z(n,1,l,1)
    def vary(a):
        return 1+a*z(n,b,1,1)
    # Frontal dipole, precordial R progression, independent repolarization.
    direction = np.cos(np.deg2rad(axis-pattern([0,60,0,0,0,0,0,0])))
    direction[:,:,2:] = pattern([.26,.52,.82,1.13,1,.87])*scatter(.10)[:,:,2:]
    gain = (1+.13*z(n,1,1,1)).clip(.58,1.4)*vary(.035)
    width = q*vary(.021)
    voltage = gain*(direction*bump(0,width*.135)
        - pattern([.14,.18,.08,.09,.13,.23,.23,.20])*scatter(.17)*bump(-width*.48,width*.107)
        - pattern([.23,.27,.85,.83,.57,.32,.26,.21])*scatter(.15)*bump(width*.52,width*.13))
    voltage += (.124+.022*z(n,1,1,1))*pattern([.70,1,.24,.53,.76,.93,.92,.83])*scatter(.12)*vary(.06)*bump(-p+z(n,b,1,1)*3,26+z(n,1,1,1)*2)
    voltage += amp*pattern([.65,.81,-.28,.45,.77,1,1,1])*scatter(.069)*vary(.055)*bump(t+z(n,b,1,1)*5,51+4*z(n,1,1,1))
    plateau = .25*(1+np.tanh((u-.88*width)/9))*(1-np.tanh((u-169)/20))
    voltage += st*pattern([.42,.63,-.5,.47,.71,1,1,1])*scatter(.08)*plateau
    # Respiratory baseline, mains and myoelectric contamination
    voltage += drift*np.sin(z(n,b,l,1)*4+time*.0025*(1+.32*z(n,b,1,1)))
    voltage += line*np.sin(z(n,b,l,1)*3 + time*(.10 if rep%2 else .12)*np.pi)
    voltage += emg*z(*voltage.shape)
    burst = (rand((n,b,l,1))<motion)*z(n,b,l,1)*.56
    voltage += burst*bump(75+z(n,b,l,1)*165,22+rand((n,b,l,1))*55)
    fail = rand((n,b,l))<bad
    voltage[fail] = np.nan
    return voltage, report[order].astype('f'), truth, np.argsort(order)
