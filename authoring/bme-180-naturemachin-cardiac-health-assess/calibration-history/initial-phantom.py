"""Private vectorcardiographic beat and optical pulse simulator."""
import numpy as np

# channels, conduction mix, wander, noise, motion incidence, loss incidence,
# stretch span, repolarization jitter, peripheral delay jitter (samples)
PROFILES = [
    ([1,12], .25,.055,.022,.25,.08,.14,6,2),
    ([12,0], .40,.060,.026,.21,.07,.12,7,2),
    ([10,1,12], .35,.13,.032,.41,.13,.18,7,3),
    ([7,12], .45,.08,.029,.27,.07,.14,6,2),
    ([12,10], .24,.09,.023,.34,.09,.16,8,2),
    ([0,1,12], .38,.11,.026,.48,.12,.15,9,4),
    ([1,12], .55,.09,.034,.30,.08,.18,8,2),
    ([12,7,10], .32,.16,.038,.38,.11,.19,9,4),
    ([0,12,10], .46,.10,.030,.43,.14,.16,9,3),
    ([1,7,12], .42,.14,.035,.46,.10,.21,8,3),
    ([12,1,0,7], .36,.17,.039,.50,.16,.20,10,4),
    ([10,12,7,1], .54,.14,.040,.58,.16,.22,10,5)
]
N = 32
PATIENTS = 12
T = np.arange(200)
def electrodes(r):
    # Frontal-plane lead fields, then six anterior-to-lateral pickup vectors.
    field = np.array([[1,0,0],[.5,.866,0],[-.55,.03,.8],[-.31,.1,1.08],
                      [.06,.18,1.15],[.55,.12,.92],[.93,.18,.49],[1,.13,.05]])
    field[2:] += r.normal(0,.08,(6,3))
    a = r.uniform(-.30,.28)
    return field @ np.array([[np.cos(a),np.sin(a),0],[-np.sin(a),np.cos(a),0],[0,0,1]])

def subject(seed, profile):
    ids,mix,drift,noise,burst,drop,span,tj,pj = profile
    ids = np.array(ids)
    r = np.random.default_rng(seed)
    field = electrodes(r)
    mode = np.r_[np.repeat([0,1],9), r.random(N)<mix][:,None]
    d = np.r_[np.tile(np.linspace(-1,1,9),2),r.uniform(-1,1,N)][:,None]
    def jitter(m):
        return np.r_[np.zeros(18),r.uniform(-m,m,N)][:,None]
    offset = jitter(10)
    stretch = 1 + jitter(span)
    t = T-70-offset
    u = t / stretch
    def g(x,mu,s):
        return np.exp(-.5*((x-mu)/s)**2)
    def wave(normal,wide):
        a,b = np.array([normal,wide])+r.normal(0,.048,(2,3))
        return (a+(b-a)*mode) + d*r.normal(0,.09,(1,3))
    duration = r.uniform(.90,1.1)*(1+.47*mode-.07*d)
    p = g(t,-43+3*d,6.7)*(1-.84*mode)
    q = g(u,-6.0*duration,2.2*duration)
    v = g(u,0,2.85*duration)
    s = g(u,6.7*duration,3.0*duration)
    late = g(u,12.5*duration,2.4*duration)*mode
    repol = t-jitter(tj)
    st = .5*(np.tanh((t-21-7*mode)/3.5)-np.tanh((repol-51+4*d)/6))
    tw = g(repol,69+7*mode-9*d,r.uniform(12,16)*(1+.14*mode))
    def add(signal,vec):
        return signal[:,None,:]*vec[:,:,None]
    loop = (add(p,.17*wave([.44,.7,.05],[.2,.4,0]))+
            add(q,.39*wave([-.42,-.28,.68],[.45,-.35,-.5]))+
            add(v,wave([.92,.88,.44],[-.62,.98,1.05]))+
            add(s,wave([-.17,-.35,-.95],[.98,-.37,-.62]))+
            add(late,.52*wave([-.1,-.1,.2],[.84,-.18,-.32]))+
            add(st,(.035+.115*d)*wave([.58,.45,-.54],[-.58,-.28,.71]))+
            add(tw,(.33+.10*d)*wave([.81,.53,.33],[.54,-.71,-.55])))
    loop *= (r.uniform(.83,1.10)*(1+.10*d+jitter(.038)))[:,None,:]
    core = field @ loop
    i,ii = core[:,0],core[:,1]
    ecg = np.concatenate([np.stack([i,ii,ii-i,-(i+ii)/2,i-.5*ii,ii-.5*i],1),core[:,2:]],1)
    foot = r.uniform(28,37) + 8*mode - 8*d + jitter(pj)
    tau = r.uniform(12,16)*(1-.1*d+.08*mode)
    z = np.maximum((t-foot)/tau,0)
    pulse = (z*z*np.exp(2-z)/4+.18*g(t,foot+4.8*tau,9))
    pulse *= r.uniform(.86,1.09)*(1-.32*mode+.26*d+jitter(.035))
    full = np.concatenate((ecg,pulse[:,None]),1)
    ref = full[:18].reshape(2,9,13,200)
    truth = ecg[18:]
    y = full[18:,ids].copy()
    c = len(ids)
    level = np.where(ids==12,.30,1.)[None,:,None]
    y *= 1 + r.uniform(-.16,.16,(1,c,1))*level + r.normal(0,.027,(N,c,1))*level
    y += drift*level*np.sin(r.uniform(.004,.031,(N,c,1))*T+r.uniform(0,6.28,(N,c,1)))
    y += noise*r.normal(size=y.shape)
    y += .46*noise*np.sin(r.choice([50,60])*2*np.pi*T/250+r.uniform(0,6.28,(N,c,1)))
    for b,k in zip(*np.where(r.random((N,c))<burst)):
        x = (T-r.uniform(16,177))/r.uniform(3,15)
        y[b,k] += np.exp(-.5*x*x)*(r.uniform(-.5,.5)+.12*r.normal(size=200))
    lost = r.random((N,c,8)) < drop
    # Do not permit simultaneous electrical and optical blackout over a beat.
    for b in range(N):
        if lost[b,ids!=12,2:4].any():
            lost[b,ids==12,3:7] = False
    y[np.repeat(lost,25,axis=-1)] = 0.
    return ids, ref, y, lost, truth

def suite(seed):
    for j,p in enumerate(PROFILES):
        for k in range(PATIENTS):
            yield j, subject([seed,j,k],p)
