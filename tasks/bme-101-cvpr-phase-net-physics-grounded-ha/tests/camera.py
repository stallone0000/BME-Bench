"""Independent streaming camera fixtures, with calibration checks."""
import numpy as np

# Fixed acquisition schedule. Columns are f, d, missing count, half outage, field and noise scales.
ROWS = [
(1.19,.042,2,6,.54,.045),(1.51,.064,7,7,.57,.066),
(1.72,.053,4,6,.47,.045),(1.07,.081,10,9,.59,.08),
(1.92,.062,5,6,.53,.052),(1.38,.096,9,7,.56,.056),
(1.28,.046,3,6,.52,.033),(2.12,.042,6,6,.51,.047),
(.97,.075,13,9,.54,.086),(1.62,.059,8,7,.59,.047),
(1.82,.068,10,8,.51,.06),(2.22,.083,12,9,.62,.085)]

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
    theta = U(0,TAU)+np.cumsum(TAU*F/30)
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
    return z[150:], 60*np.convolve(F,np.ones(30)/30,'valid')[-840:]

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
    rng = np.random.default_rng([938271,row,rep])
    U = rng.uniform
    f,d,m,half,scale,noise = ROWS[row]
    z,bpm = physiology(rng,f,d,rep>=2)
    t = np.arange(840)[:,None]/30
    y,x = np.indices((8,8)).reshape(2,64)/7
    shape = (840,64)
    s = U(.35,1.38,64)
    p,q = s*U(.38,.72,64),s*U(-.78,.78,64)
    angle = TAU*(1.18*t+x-y)
    def wave(rate):
        return np.sin(TAU*rate*t + U(0,TAU))
    def field(rate,pos):
        sweep = rate*t+pos+.14*wave(.23)
        motion = .53*np.sin(TAU*sweep+U(0,6.28))
        flare = .42*np.exp(-40*(pos-.5-.45*wave(.31))**2)*wave(2.1)
        tint = .33*wave(.36)*U(-1,1,64)
        return scale*(motion+flare+tint+.39*rng.standard_normal(shape)+.18*wave(.09))
    L = field(.47+.13*row if row%3 else f,x)
    C = field(1.18 if row%2 else 1.95,y)
    a = p*L+q*C+.056*np.sin(angle+U(0,TAU))
    mask = U(size=shape).argsort(axis=1)>=m
    for j in range(4):
        start = 150+170*j+rng.integers(0,130)
        mask[start:start+2*half+j] = False
    check_rank(L,C,angle,mask)
    best = np.sort(np.where(mask,abs(a),np.inf),axis=1)[120:834,:7]
    assert np.mean(best[np.isfinite(best)]**2)**.5 <= .60*.0455
    ref = U(.17,.86,(64,3))*(1+.22*wave(.23)+.09*wave(1.41))[:,:,None]
    gain = np.broadcast_to(U(.002,.008,64),shape)
    sd = .1+noise*U(0,1,64)*(1+.3*wave(.17))
    sd[:,row:row+3] = U(.65,1.6,3)
    depth = np.stack((.032*L+.019*C,.032*L+gain*(z[:,None]+a+sd*rng.standard_normal(shape)),
                      .032*L-.019*C),2)
    frames = np.dstack((ref*np.exp(-depth)*mask[:,:,None],ref,gain,sd))
    return frames.reshape(840,8,8,8),a,z,bpm
