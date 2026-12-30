"""Independent streaming camera fixtures, with calibration checks."""
import numpy as np

# f, excursion, missing sites, outage duration, field amplitude, noisy sites
ROWS = [
    (.96,.035, 1, 3,.046, 1), (1.34,.070, 6, 6,.066, 4),
    (1.62,.043, 4, 4,.050, 2), (1.13,.093,12,11,.083, 7),
    (1.88,.050, 3, 3,.055, 2), (1.47,.057, 7, 7,.062, 4),
    (1.08,.038, 2, 3,.052, 1), (2.15,.042, 2, 2,.048, 2),
    (.99,.066, 8, 8,.072, 5), (1.75,.054, 5, 5,.058, 4),
    (2.01,.068, 4, 4,.060, 4), (2.26,.059, 6, 5,.066, 5)]
TAU = 2*np.pi

def physiology(rng, f, d, tissue):
    t = np.arange(-150,840)/30
    U = rng.uniform
    def wave(rate):
        return np.sin(TAU*rate*t + U(0,TAU))
    if tissue:
        F = f+U(-2,2)/60+1.5*d*(.77*wave(U(.10,.18))+.23*wave(.27))+wave(.041)/30
    else:
        F = f+U(-.04,.04)+d*(.78*wave(U(.043,.079))+.31*wave(.123))
    assert .75 <= F.min() and F.max() <= 2.5
    theta = U(0,TAU)+TAU*np.cumsum(F)/30
    if not tissue:
        z = ((1+.089*wave(.096))*np.sin(theta)+U(.115,.185)*np.sin(2*theta+U(-1,1))
             +.043*np.sin(3*theta+.35))
    else:
        z = np.zeros_like(F)
        for h,(amp,offset) in enumerate(zip((1,U(.17,.31),.075),(0,-.75,-1.4)),1):
            w = TAU*h*F
            alpha, k, Q = 1.3*w, (1.18*w)**2, np.exp(-1j*w/30)
            env = amp*(1+.13*wave(.232)+.075*wave(.065))
            beta = h*theta+offset+(h-1)*(.35*wave(.077)+U(-.6,.6))
            drive = (env*np.exp(1j*beta)*(900*(1-Q)**2+30*alpha*(1-Q)+k*Q)).real
            x = v = 0.
            for i in range(len(t)):
                v = (drive[i]+30*v-k[i]*x)/(30+alpha[i])
                x += v/30
                z[i] += x
    return z[150:], np.convolve(F,np.full(30,2.),'valid')[-840:]

def check_rank(L,C,angle,mask):
    # Project out one common signal per frame, using a Schur complement.
    basis = np.stack([L,C,np.sin(angle),np.cos(angle)],2)*mask[:,:,None]
    gram = np.zeros((130,130))
    for j in range(64):
        idx = [j,j+64,128,129]
        b = basis[:,j]
        gram[np.ix_(idx,idx)] += b.T@b
    sums = np.column_stack((basis[:,:,0],basis[:,:,1],basis[:,:,2:].sum(1)))
    sums /= np.sqrt(mask.sum(1).clip(1))[:,None]
    assert np.linalg.eigvalsh(gram-sums.T@sums)[0] > 1e-7

def recording(row, rep):
    rng = np.random.default_rng([453907,row,rep])
    U = rng.uniform
    f,d,m,length,scale,bad = ROWS[row]
    z,bpm = physiology(rng,f,d,rep>=2)
    t = np.arange(840)[:,None]/30
    y,x = np.indices((8,8)).reshape(2,64)/7
    shape = (840,64)
    mask = U(0,1,shape).argsort(axis=1)>=m
    for j in range(4):
        start = 132+173*j+rng.integers(0,135)
        mask[start:start+length+j%2] = False
    s = U(.35,1.38,64)
    p,q = s*U(.38,.72,64),s*U(-.78,.78,64)
    angle = TAU*(1.18*t+x-y)
    ripple = .056*np.sin(angle+U(0,TAU))
    def field(freq,pos):
        motion = np.sin(TAU*(freq*t+pos+.18*np.sin(2*t))+U(0,TAU))
        glare = np.exp(-((t-U(5,23))/.48)**2)
        return scale*((1+2*glare)*motion+.43*np.sin(TAU*(.29*t-pos))+
                      .35*rng.standard_normal(shape))
    L = field(f if row%2 else .67,x+.3*y)
    C = field(1.18 if row%3 else f,y-.6*x)
    a = p*L+q*C+ripple
    check_rank(L,C,angle,mask)
    best = np.sort(np.where(mask,abs(a),np.inf),axis=1)[120:834,:7]
    assert np.mean(best[np.isfinite(best)]**2)**.5 <= .60*.0455
    gain = U(.002,.008,64)*np.ones(shape)
    sd = U(.1,.111,shape)
    drift = (np.arange(840)[:,None]//53+np.arange(bad))%64
    sd[np.arange(840)[:,None],drift] = U(.55,1.6,drift.shape)
    depth = np.stack((.032*L+.019*C,.032*L+gain*(z[:,None]+a+sd*rng.standard_normal(shape)),
                      .032*L-.019*C),2)
    ref = U(.3,.93,(64,3))*(1+.27*np.sin(t[:,:,None]*[1.,.9,.8]))
    frames = np.dstack((ref*np.exp(-depth)*mask[:,:,None],ref,gain,sd))
    return frames.reshape(840,8,8,8),a,z,bpm
