    @staticmethod
    def recover(regions,context):
        n = regions.shape[1]
        ref = highpass(context)
        design = np.vstack([ref,np.diff(ref,prepend=ref[:,:1],axis=1)]).T
        x = highpass(regions)
        pulse = np.zeros(n)
        weights = np.ones_like(x)
        prior = None
        for iteration in range(4):
            cleaned = cancel(x,design,weights,pulse,prior)
            if iteration:
                # Align to the recovered pulse without flattening respiratory modulation.
                gains = (weights*cleaned*pulse).sum(1)/(weights*pulse**2).sum(1)
                gains = gains[:,None].clip(.43,1.7)
            else:
                gains = np.median(abs(cleaned),axis=1,keepdims=True).clip(.45,2.)
            y = np.median(cleaned/gains,axis=0) if not iteration else pulse
            for j in range(3):
                err = cleaned-gains*y
                local = uniform_filter1d(np.minimum(err**2,16),size=25,axis=1)
                level = .06+np.median(local,axis=1,keepdims=True)
                wt = np.minimum(1,(2.7*level/(local+.02))**2)
                wt *= 1/(1+err**2/(8*level))
                w = wt/(.5*level+.5*local+.06)
                y = (w*gains*cleaned).sum(0)/(w*gains**2).sum(0)
            # Persistent excess residual power is evidence of tracking loss
            # even if several neighboring patches fail together.
            power = uniform_filter1d(np.minimum(cleaned**2,36.),31,axis=1)
            factor = np.minimum(1,(2.6*np.median(power,axis=1,keepdims=True)/(power+.01))**3)
            weights = wt*factor
            w *= factor
            y = (w*gains*cleaned).sum(0)/(w*gains**2).sum(0)
            y = y/np.std(y)
            if iteration==0:
                phase = initialize(y)
            phase,pulse = fit_pulse(y,phase,5 if iteration==0 else 3)
            pulse = (pulse-pulse.mean())/pulse.std()
            prior = gains
        return pulse


from scipy.linalg import solveh_banded
from scipy.ndimage import uniform_filter1d, gaussian_filter1d as blur
from scipy.signal import sosfiltfilt,butter,hilbert


def highpass(x):
    filt = butter(4,.50,btype='highpass',fs=30,output='sos')
    return sosfiltfilt(filt,x,padtype='even',padlen=100)


def cancel(x,d,w,pulse,prior):
    n = x.shape[1]
    cleaned = np.zeros_like(x)
    norm = np.zeros(n)
    target = x if prior is None else x-prior*pulse
    # A single exposure delay per motion vector, local color mixing.
    def solve(a,b,weight,ridge):
        mat = a.T[None,:,:]*weight[:,None,:]
        return np.linalg.solve(mat@a+ridge,mat@b[:,:,None])
    coef = solve(d,target,w,np.eye(6)*2)
    for _ in range(2):
        resid = target-(d@coef)[:,:,0]
        coef = solve(d,target,w*np.minimum(1,1.6/(1.e-6+abs(resid))),np.eye(6)*2)
    global_fit = (d@coef)[:,:,0]
    residual = target-global_fit
    weight = w*np.minimum(1,1.6/(1.e-6+abs(residual)))
    half = 180 if prior is None else 108
    for c in range(0,n+1,36):
        s = slice(max(0,c-half),min(c+half,n))
        win = .5+.5*np.cos((np.arange(n)[s]-c)*np.pi/half)
        a = d[s,:3]
        delta = solve(a,residual[:,s],win*weight[:,s],np.eye(3)*(55 if prior is None else 12))
        cleaned[:,s] += win*(a@delta)[:,:,0]
        norm[s] += win
    return x-global_fit-cleaned/norm


def initialize(x):
    c = np.arange(0,len(x),10)
    seq = np.lib.stride_tricks.sliding_window_view(np.pad(x,75),151)[c]
    p = abs(np.fft.rfft(np.hanning(151)*seq,900))**2
    bins = np.arange(22,84)
    s = p[:,bins]+.48*p[:,2*bins]
    s /= s.max(axis=1,keepdims=True)+1.e-8
    penalty = ((bins[:,None]-bins)/4.7)**2
    path = []
    v = s[0]
    for row in s[1:]:
        q = v[:,None]-penalty
        path.append(q.argmax(0))
        v = row+q.max(0)
    ids = [v.argmax()]
    for a in path[::-1]:
        ids.append(a[ids[-1]])
    p0 = np.cumsum(np.interp(np.arange(len(x)),c,bins[ids[::-1]]))*np.pi/450
    baseband = blur(x*np.exp(-1j*p0),10,mode='constant')
    return p0+np.unwrap(np.angle(baseband))


def regularize(diag,rhs,penalty):
    # Second-difference precision with free endpoints.
    bands = np.zeros((3,len(rhs)))
    bands[0] = diag+6*penalty
    bands[0,[0,-1]] -= 5*penalty
    bands[0,[1,-2]] -= penalty
    bands[1] = -4*penalty
    bands[1,[0,-2]] = -2*penalty
    bands[2] = penalty
    return solveh_banded(bands,rhs,lower=True)


def fit_pulse(x,phase,steps):
    amp = np.full_like(x,1.33)
    k = np.array([1,2,2,3,3])[:,None]
    offset = np.array([0,0,-1,0,-1])[:,None]*np.pi/2
    for j in range(steps):
        angles = phase*k+offset
        b = np.cos(angles)
        basis = amp*b
        # Track slow changes in the reflected wave with partial pooling.
        base = np.linalg.solve(basis@basis.T+np.diag([0,10,10,25,25]),basis@x)
        base /= max(.5,base[0])
        coeff = base[:,None]*np.ones_like(basis)
        if j:
            residue = x-base@basis
            coeff[1:3] += .62*uniform_filter1d(basis[1:3]*residue,270,axis=1)
        shape = (coeff*b).sum(0)
        g = -(coeff*k*np.sin(angles)).sum(0)
        wt = 1/(1+((x-amp*shape)/1.0)**2)
        amp = regularize(wt*shape**2+.04,wt*shape*x+.04*1.33,36000).clip(.45,2.2)
        slope = g*amp
        phase = regularize(wt*slope**2+.025,(wt*slope**2+.025)*phase+wt*slope*(x-amp*shape),65000)
    return phase,amp*(coeff*np.cos(phase*k+offset)).sum(0)
