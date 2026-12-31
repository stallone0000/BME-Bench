"""Robust recursive registration of a moving pair of electrical leads."""
from functools import lru_cache
import numpy as np
from numba import njit


@njit
def interpolate(row, v):
    t = min(199.,max(0.,v))
    i = min(198,int(t))
    f = t-i
    a,b,c,d = row[max(i-1,0)],row[i],row[i+1],row[min(i+2,199)]
    p,q,r = .5*(c-a), a-2.5*b+2*c-.5*d, .5*(3*(b-c)+d-a)
    return b+f*(p+f*(q+f*r)),p+f*(2*q+3*f*r)


@njit
def point(bank,ch,t,e):
    z = min(8.,max(0.,4*(e+1)))
    i = min(7,int(z))
    a,da = interpolate(bank[i,ch],t)
    b,db = interpolate(bank[i+1,ch],t)
    return a+(z-i)*(b-a),da+(z-i)*(db-da),4*(b-a)


@njit
def phase(u,s,q):
    # Inverse clock and its derivatives wrt trigger, dilation and recovery lag.
    if u<36:
        return u,-1.,0.,0.
    if u<50-20*s:
        k = 14/(14-20*s)
        return 36+k*(u-36),-k,20*k*(u-36)/(14-20*s),0.
    if u<90+20*s:
        k = 1/(1+s)
        return 70+(u-70)*k,-k,-(u-70)*k*k,0.
    if u<126+q:
        k = 36/(36+q-20*s)
        f = (u-90-20*s)*k/36
        return 90+36*f,-k,-20*k*(1-f),-k*f
    return u-q,-1.,0.,-1.


@njit
def recovery(v,e,h,first):
    if first:
        return e,1.,0.
    k = .8*min(1.,max(0.,(v-90)/12))
    return e+k*(h-e),1-k,.8*(h-e)/12 if 90<v<102 else 0.


@njit
def orient(bank,y,valid,ids,x):
    # Profile over the complex gain of the electrical pair at each trigger.
    lowest = 1.e30
    k = int(round(4*(1+x[1])))
    for lag in range(-10,11):
        aa,ab,bb,ay,by = 0.,0.,0.,0.,0.
        for c in range(2):
            a0,b0,y0,n = 0.,0.,0.,0.
            for j in range(44,104,2):
                if valid[c,j]:
                    a = bank[k,ids[c],j-lag]
                    b = (2*c-1)*bank[k,ids[1-c],j-lag]
                    val = y[c,j]
                    a0 += a
                    b0 += b
                    y0 += val
                    n += 1.
                    aa += a*a
                    ab += a*b
                    bb += b*b
                    ay += a*val
                    by += b*val
            if n:
                aa -= a0*a0/n
                ab -= a0*b0/n
                bb -= b0*b0/n
                ay -= a0*y0/n
                by -= b0*y0/n
        det = (aa+.13)*(bb+.13)-ab*ab
        real = ((ay+.1)*(bb+.13)-by*ab)/det
        imag = (by*(aa+.13)-(ay+.1)*ab)/det
        real = max(.32,min(1.32,real))
        imag = max(-1.,min(1.,imag))
        score = real*(real*aa-2*ay)+imag*(imag*bb-2*by)+2*real*imag*ab
        score += .012*(lag-x[0])**2
        if score<lowest:
            lowest = score
            delay = lag
            theta = np.arctan2(imag,real)
            gain = np.hypot(imag,real)
    x[0] = delay
    x[5] = theta
    x[6] = min(1.25,max(.75,gain))


@njit
def shapes(v):
    left = np.tanh((v-91.)/5.)
    right = np.tanh((v-128.)/8.)
    flat = .25*(1+left)*(1-right)
    rate = .25*((1-left*left)*(1-right)/5.-(1+left)*(1-right*right)/8.)
    tail = np.exp(-.5*((v-146.)/14.)**2)
    return flat,rate,tail,-tail*(v-146.)/196.


@njit
def pulse(v,offset):
    value = np.exp(-.005*(v-offset)**2)
    return value,-.01*(v-offset)*value


@njit
def fit(bank,y,valid,ids,prior,h,first,missing,age,switched,axes,scale,start=None):
    # Delay, effort, dilation, QT, pulse lag, angle, common and differential gain,
    # followed by per-channel baseline coefficients.
    x = prior.copy()
    if start is not None:
        x[:] = start
    elif not missing:
        orient(bank,y,valid,ids,x)
    center = prior.copy()
    sd = np.array([1.35,.34,.063,2.5,1.65,.08,.063,.032])
    if first:
        sd[:7] = np.array([8.,.76,.135,6.,3.,.62,.16])
    else:
        sd[0] *= np.sqrt(age+1.)
        sd[2:5] *= np.sqrt(age+1.)
        if abs(x[5]-prior[5])>.24 or abs(x[6]-prior[6])>.18:
            sd[5],sd[6] = .67,.20
            center[5],center[6] = 0.,1.
    precision = np.empty(25)
    precision[:8] = (.047/sd)**2
    for k in range(8,20):
        precision[k] = (.047/((.10 if k<16 else .04)*(1. if k%4<2 else .75)))**2
    # Parameter 20 describes optical mismatch relative to the observed ECG gain.
    precision[20] = (.047/.032)**2
    # Two possible ventricular fields, background and vascular drift.
    precision[21:] = (.047/scale)**2
    if missing:
        precision[6] = (.047/.036)**2
    cap = np.array([2.6,.46,.115,4.,3.5,.35,.22,.06])
    bound = np.array([10.,1.,.22,11.,5.,.87,.36,.065])
    design = np.zeros((25,600))
    residual = np.empty(600)
    loops = 5 if start is not None else (6 if missing else 9)
    for it in range(loops):
        influence = .19 if it==0 else (.105 if it<3 else .064)
        if start is not None:
            influence = .060
        ct,st = np.cos(x[5]),np.sin(x[5])
        loss = 0.
        m = 0
        for j in range(200):
            u = j-x[0]
            if not missing:
                v,vd,vs,vq = phase(u,x[2],x[3])
                local,ed,ev = recovery(v,x[1],h,first)
                a,at,ae = point(bank,ids[0],v,local)
                b,bt,be = point(bank,ids[1],v,local)
                flat,df,tail,dt = shapes(v)
                basis = (flat-.75*tail,flat+.75*tail,flat+.4*tail)
                deriv = (df-.75*dt,df+.75*dt,df+.4*dt)
                for k in range(3):
                    a += axes[0,k]*x[21+k]*basis[k]
                    b += axes[1,k]*x[21+k]*basis[k]
                    at += axes[0,k]*x[21+k]*deriv[k]
                    bt += axes[1,k]*x[21+k]*deriv[k]
                at += ae*ev
                bt += be*ev
            for c in range(2 if missing else 0,3):
                if not valid[c,j]:
                    continue
                for k in range(8):
                    design[k,m] = 0.
                for k in range(20,25):
                    design[k,m] = 0.
                if c==2:
                    pred,slope,de = point(bank,12,u-x[4],x[1])
                    gain = x[6]+x[20]
                    for k in (21,22,24):
                        value,rate = pulse(u-x[4],137. if k==21 else (155. if k==22 else 146.))
                        pred += x[k]*value
                        slope += x[k]*rate
                        design[k,m] = gain*value
                    design[0,m],design[1,m],design[4,m] = -gain*slope,gain*de,-gain*slope
                    design[6,m] = design[20,m] = pred
                    pred *= gain
                else:
                    ca,cb = (ct,-st) if c==0 else (st,ct)
                    g = x[6]+(1-2*c)*x[7]
                    for k in range(3):
                        design[21+k,m] = g*(ca*axes[0,k]+cb*axes[1,k])*basis[k]
                    base = ca*a+cb*b
                    pred = g*base
                    slope = g*(ca*at+cb*bt)
                    design[0,m] = slope*vd
                    design[1,m] = g*(ca*ae+cb*be)*ed
                    design[2,m],design[3,m] = slope*vs,slope*vq
                    design[5,m] = g*(cb*a-ca*b)
                    design[6,m],design[7,m] = base,(1-2*c)*base
                t = (j-99.5)*.01
                off = 8+c*4
                for k in range(8,20):
                    design[k,m] = 0.
                design[off,m],design[off+1,m] = 1.,t
                design[off+2,m] = 1.5*t*t-.5
                design[off+3,m] = (2.5*t*t-1.5)*t
                for k in range(off,off+4):
                    pred += design[k,m]*x[k]
                err = y[c,j]-pred
                wt = 1./np.sqrt(1+(err/influence)**2)
                loss += influence**2*np.log1p((err/influence)**2)
                residual[m] = err*wt
                for k in range(25):
                    design[k,m] *= wt
                m += 1
        # The packet mask is constant within a fit, so zero padding stays zero.
        residual[m:] = 0.
        normal = design@design.T
        rhs = design@residual
        for k in range(25):
            normal[k,k] += precision[k]
            rhs[k] -= (x[k]-center[k])*precision[k]
            loss += (x[k]-center[k])**2*precision[k]
        delta = np.linalg.solve(normal,rhs)
        for k in range(8):
            base = 1. if k==6 else 0.
            x[k] = base+min(bound[k],max(-bound[k],x[k]-base+max(-cap[k],min(cap[k],delta[k]))))
        x[8:] += delta[8:]
        for k in range(21,25):
            x[k] = min(.22,max(-.22,x[k]))
        x[20] = max(-.11,min(.11,x[20]))
    return loss+(.018 if switched else 0.),x,normal


@njit
def synth(bank,x,h,first,amp,axes):
    out = np.empty((1,12,200))
    for j in range(200):
        v = phase(j-x[0],x[2],x[3])[0]
        e = recovery(v,x[1],h,first)[0]
        flat,_,tail,_ = shapes(v)
        for k in range(12):
            out[0,k,j] = (amp*point(bank,k,v,e)[0]
                + axes[k,0]*x[21]*(flat-.75*tail)
                + axes[k,1]*x[22]*(flat+.75*tail)
                + axes[k,2]*x[23]*(flat+.4*tail))
    return out


@lru_cache(maxsize=1)
def schedules():
    # Hypotheses are independent of the subject and contain no recordings.
    bank = []
    for duration in range(6, 11):
        for start in range(1, 15):
            for pause in range(1, 16-start):
                for a in (1, 2):
                    for d in (3, 4):
                        for left, right in ((a,d),(d,a)):
                            path = np.zeros(32, dtype=int)
                            path[start:start+duration] = left
                            path[start+duration+pause:start+pause+16] = right
                            bank.append(path)
    return np.array(bank).T.copy()


def condition(head,x,cov,missing):
    # Likelihood of signed episodes versus baseline using load estimates
    # after fitting the clock, lead geometry and pulse nuisance terms.
    states = schedules()
    if not hasattr(head, 'weights'):
        head.weights = np.zeros(states.shape[1])
        head.beat = 0
        head.amplitudes = np.array([.13,-.13,.13,-.13])
        head.support = np.ones(4)
    choices = np.zeros((5,2))
    choices[1:3,0] = head.amplitudes[:2]
    choices[3:,1] = head.amplitudes[2:]
    sigma = np.array([.048,.061]) if missing else np.array([.029,.035])
    estimates = x[21:23].copy()
    # The broad delayed component trades off against wander and
    # optical drift, especially in the absence of both electrical axes.
    response = np.array([.72,.48]) if missing else np.array([.90,.78])
    err = (choices*response-estimates)/sigma
    score = -.5*np.sum(err**2,axis=1)
    index = states[head.beat]
    head.beat += 1
    # A single retained contact artifact must not lock out other paths.
    head.weights += np.maximum(score-score.max(),-6.)[index]
    head.weights -= head.weights.max()
    mass = np.bincount(index,weights=np.exp(head.weights),minlength=5)
    mass /= mass.sum()
    selected = np.argmax(mass)
    target = choices[selected].copy()
    if selected:
        k = (selected-1)//2
        estimate = np.copysign(np.clip(estimates[k]*np.sign(target[k])/response[k],.075,.20),target[k])
        mix = .07 if missing else .37
        target[k] += mix*(estimate-target[k])
        if not missing:
            i = selected-1
            head.support[i] += mass[selected]
            head.amplitudes[i] += mass[selected]*(estimate-head.amplitudes[i])/head.support[i]
    # Conditional correction to the background and vascular estimates.
    target = .83*target + .17*(mass @ choices)
    gain = np.linalg.solve(cov[21:23]+np.eye(2)*.00008, target-estimates)
    x[23:] += cov[23:] @ gain
    x[21:23] = target


def decode(head, y, ids, lost, ref):
    if not ref.any():
        return np.zeros((1,12,200))
    order = ids.argsort()
    ids = ids[order]
    valid = np.repeat(~lost[0,order],25,axis=1)
    y = y[0,order].astype(float)
    missing = not valid[:2].any()
    first = not hasattr(head,'last')
    prior = np.zeros(25)
    prior[6] = 1.
    mode,h,age = -1,0.,0
    if not first:
        mode,h,age,prev = head.last
        prior[:7] = prev[:7]
        prior[[0,2,3,4]] *= .95
    if first:
        axes = ref[0,4,:12][:,[70,144,76]].copy()
        head.axes = axes/np.sqrt(np.mean(axes**2,axis=0))
    axes = head.axes[ids[:2]]
    scale = np.array([.092,.092,.026,.073])
    if not first:
        prior[23:] = .82*prev[23:]
        scale[2:] = .018,.057
    trials = [mode] if missing and mode>=0 else [0,1]
    choices = []
    for p in trials:
        score,x,normal = fit(ref[p],y,valid,ids,prior,h,first,missing,age,
                      mode>=0 and p!=mode,axes,scale)
        choices.append((score,p,x,normal))
    _,p,x,normal = min(choices,key=lambda item:item[0])
    cov = np.linalg.solve(normal,np.eye(25)[:,21:23].copy())*.047**2
    condition(head,x,cov,missing)
    # Re-register with the discrete state resolved to prevent a contact
    # artifact from distorting timing and background repolarization.
    prior[21:23] = x[21:23]
    scale[:2] = np.where(abs(x[21:23])>.05,.008 if missing else .015,.002)
    scale[2] = .019 if not first else .026
    _,x,_ = fit(ref[p],y,valid,ids,prior,h,first,missing,age,
                False,axes,scale,x)
    x[23] = np.clip(.70*x[23],-.042,.042)
    x[24] = np.clip(x[24],-.11,.11)
    amp = 1.
    if missing:
        x[6] = prior[6]
    else:
        amp -= .45*x[20]
    if not first and not missing and abs(x[5]-prior[5])<.15 and abs(x[6]-prior[6])<.11:
        amp += .17*(x[6]-prior[6])
        x[6] = .68*prior[6]+.32*x[6]
    head.last = p,x[1] if first else .8*h+.2*x[1],age+1 if missing else 0,x
    return synth(ref[p],x,h,first,amp,head.axes)
