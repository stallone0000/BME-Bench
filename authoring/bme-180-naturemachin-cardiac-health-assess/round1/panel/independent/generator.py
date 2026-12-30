"""Paired dipole/optical calibration, physiological memory and ambulatory acquisition."""
import numpy as np

PAIRS = [(0,7),(1,7),(0,1),(7,10)]
# rotation span, gain span, noise, motion probability, erasure rate
CONTACT = [(.84,.22,.022,.22,.075),(.63,.16,.030,.53,.080),(.74,.18,.025,.36,.155)]
# trigger, width and recovery innovations, effort cycles
ACTIVITY = [(.73,.037,1.4,1.2),(.88,.046,1.7,1.65),(1.04,.053,2.,2.1)]
N = 32
PATIENTS = 16
STRATA = ['I_V2','II_V2','I_II','V2_V5','rotation','motion','loss','gradual','moderate','brisk']
T = np.arange(200)
def electrodes(r):
    # Frontal-plane lead fields, then six anterior-to-lateral pickup vectors.
    field = np.array([[1,0,0],[.5,.866,0],[-.55,.03,.8],[-.31,.1,1.08],
                      [.06,.18,1.15],[.55,.12,.92],[.93,.18,.49],[1,.13,.05]])
    field[2:] += r.normal(0,.08,(6,3))
    a = r.uniform(-.30,.28)
    return field @ np.array([[np.cos(a),np.sin(a),0],[-np.sin(a),np.cos(a),0],[0,0,1]])

def calibration(r):
    field = electrodes(r)
    mode = np.repeat([0,1],9)[:,None]
    d = np.tile(np.linspace(-1,1,9),2)[:,None]
    t = T-70
    u = t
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
    repol = t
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
    loop *= (r.uniform(.83,1.10)*(1+.10*d))[:,None,:]
    core = field @ loop
    i,ii = core[:,0],core[:,1]
    ecg = np.concatenate([np.stack([i,ii,ii-i,-(i+ii)/2,i-.5*ii,ii-.5*i],1),core[:,2:]],1)
    foot = r.uniform(28,37) + 8*mode - 8*d
    tau = r.uniform(12,16)*(1-.1*d+.08*mode)
    z = np.maximum((t-foot)/tau,0)
    pulse = (z*z*np.exp(2-z)/4+.18*g(t,foot+4.8*tau,9))
    pulse *= r.uniform(.86,1.09)*(1-.32*mode+.26*d)
    full = np.concatenate((ecg,pulse[:,None]),1)
    return full.reshape(2,9,13,200)


def grid(bank, mode, effort, clock):
    # Effort-linear calibration and cubic interpolation with endpoint replication.
    level = (1+effort)*4
    k = np.minimum(level.astype(int),7)
    def read(shift):
        j = np.clip(i+shift,0,199)
        start = bank[mode,k,channel,j]
        return start + (level-k)*(bank[mode,k+1,channel,j]-start)
    channel = np.arange(13)[None,:,None]
    clock = clock.clip(0,199)
    i = clock.astype(int)
    f = clock-i
    a,b,c,d = [read(q) for q in (-1,0,1,2)]
    return b + .5*f*(c-a+f*(2*a-5*b+4*c-d+f*(3*(b-c)+d-a)))


def subject(seed, profile):
    pair,angle,span,noise,motion,drop,ds,dw,dq,rate = profile
    r = np.random.default_rng(seed)
    ref = calibration(r)
    def walk(bound,step):
        z = r.normal(0,step,N)
        z[0] = r.uniform(-bound*.78,bound*.78)
        for k in range(1,N):
            z[k] = np.clip(.95*z[k-1]+z[k],-bound,bound)
        return z
    outage = np.zeros(N,bool)
    for base in range(0,N,8):
        start = base+r.integers(2,7)
        outage[start:start+2] = True
    p = np.zeros(N,int)
    p[0] = r.integers(2)
    for k in range(1,N):
        p[k] = p[k-1] ^ (not outage[k] and r.random()<.14)
    phase = np.arange(N)*(rate+r.uniform(-.24,.24))*2*np.pi/N
    e = np.clip(.86*np.sin(phase+r.uniform(0,2*np.pi))+r.normal(0,.075,N),-1,1)
    h = e.copy()
    for k in range(1,N):
        h[k] = .8*h[k-1]+.2*e[k]
    dt,w,qt,pat = walk(10,ds),walk(.22,dw),walk(11,dq),walk(5,1.25)
    u = T[None,:]-dt[:,None]
    v = np.stack([np.interp(t,[0,36,50-20*s,90+20*s,126+q,199+q],
                            [0,36,50,90,126,199]) for t,s,q in zip(u,w,qt)])
    clock = np.concatenate([np.broadcast_to(v[:,None],(N,12,200)),(u-pat[:,None])[:,None]],1)
    effort = e[:,None,None]+np.clip((clock-90)/12,0,1)*(h-e)[:,None,None]
    effort[:,12] = e[:,None]
    clean = grid(ref,p[:,None,None],effort,clock)
    clean[:,:12] *= 1+r.uniform(-.04,.04,(N,1,1))
    ids = np.array([*pair,12])
    x = clean[:,ids].copy()
    cuts = [0,r.integers(7,13),r.integers(18,26),N]
    for lo,hi in zip(cuts,cuts[1:]):
        theta = r.uniform(-angle,angle)+r.normal(0,.018,hi-lo)
        co,si = np.cos(theta),np.sin(theta)
        mix = np.array([[co,-si],[si,co]]).transpose(2,0,1)
        common = 1+r.uniform(-span,span)
        x[lo:hi,2] *= common
        gain = common*(1+r.uniform(-.032,.032,(hi-lo,2,1)))
        x[lo:hi,:2] = gain*(mix@x[lo:hi,:2])
    x[:,2] *= 1+r.uniform(-.02,.02)+r.normal(0,.01,(N,1))
    scale = np.array([1.,1.,.38])[None,:,None]
    x += scale*r.uniform(.025,.14,(N,3,1))*np.sin(r.uniform(.004,.029,(N,3,1))*T+r.uniform(0,6.29,(N,3,1)))
    x += noise*r.normal(size=x.shape)
    x += .65*noise*np.sin(r.choice([50,60])*2*np.pi*T/250+r.uniform(0,6.29,(N,3,1)))
    for b,k in zip(*np.where(r.random((N,3))<motion)):
        z = (T-r.uniform(15,182))/r.uniform(1.5,10)
        x[b,k] += scale[0,k]*np.exp(-.5*z*z)*(r.uniform(-.5,.5)+.11*r.normal(size=200))
    lost = r.random((N,3,8)) < drop
    lost[outage,:2] = True
    lost[:,2,3:7] = False
    for b in np.flatnonzero(~outage):
        lost[b,r.integers(2),2:4] = False
    x[lost.repeat(25,2)] = 0
    order = r.permutation(3)
    return ids[order],ref,x[:,order],lost[:,order],clean[:,:12]

def suite(seed):
    for k in range(PATIENTS):
        for i,pair in enumerate(PAIRS):
            for j,contact in enumerate(CONTACT):
                for l,activity in enumerate(ACTIVITY):
                    yield (i,4+j,7+l),subject([seed,k,i,j,l],(pair,*contact,*activity))
