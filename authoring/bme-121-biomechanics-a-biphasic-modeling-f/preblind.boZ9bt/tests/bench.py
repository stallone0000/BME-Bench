import ctypes as ct
import numpy as np
from scipy.optimize import root

def require(ok, label):
    if not ok:
        raise ValueError(label)

def setup(path):
    global evaluate
    evaluate=ct.CDLL(str(path)).evaluate
    evaluate.argtypes=[ct.c_int]+[ct.c_double]*3+[ct.c_void_p]*4

def fields(c,m,loads,states=None):
    n,A,B=c['n'],c['a0'],c['b0']
    m=np.ascontiguousarray(m,float)
    x=np.r_[np.zeros(n+2),A,B]
    def residual(z):
        r=np.empty(n+4)
        evaluate(n,A,B,p,m.ctypes.data,z.ctypes.data,r.ctypes.data,None)
        return r
    rows=[]
    prev=0
    for i,P in enumerate(loads):
        if states is None:
            for p in np.linspace(prev,P,1+int(np.ceil(abs(P-prev)/.55)))[1:]:
                sol=root(residual,x,options=dict(xtol=1e-11,diag=np.r_[np.ones(n+1),1000.,1.,1.]))
                x=sol.x
                require(np.max(abs(residual(x)))<1e-8,f'reference convergence {p} {sol.message}')
            prev=P
        else:
            x=np.ascontiguousarray(states[i,:n+4],float)
        r=np.empty(n+4)
        y=np.empty(7*n+1)
        u=x[:n+1]
        q,a,b=x[-3:]
        require(np.isfinite(x).all() and 0<a<b and q<0 and
                np.all(np.diff(np.linspace(a,b,n+1)-u)>0),'orientation')
        status=evaluate(n,A,B,P,m.ctypes.data,x.ctypes.data,r.ctypes.data,y.ctypes.data)
        require(not status and np.isfinite(y).all() and (y[:n]>0).all(),'physical fields')
        require(max(abs(r[-2:]))<=1e-8 and np.max(abs(r))<=1e-7,'balance')
        require(abs(y[-1]-1)<=1e-6,'solid area')
        pore=np.cumsum(y[:n][::-1])[::-1]
        mid=pore[n//2]/P
        if states is not None:
            require(abs(states[i,-1]-mid)<=1e-7,'midwall')
        Q=-2*np.pi*q
        obs=[np.log(a/A),np.log((b-a)/(B-A)),np.log(Q),
             (u[n//2]-(u[0]+u[-1])/2)/(b-a),mid]
        rows.append((obs,[b-a,b+a,b*b-a*a],Q,y[n:3*n],pore[1:],y[3*n:5*n],y[5*n:-1]))
    return list(map(np.array,zip(*rows)))

# Twelve strata defined by geometry, material and coupling.
bank=[
(.26,.156,16,165,12,1.5,5,.11,.39,.0021,0),
(.28,.15,22,237,17,2.5,4,.073,.46,.0046,1),
(.39,.09,24,252,19,2.1,6,.09,.37,.0033,1),
(.36,.096,18,228,16,1.3,5,.068,.48,.0016,0),
(.32,.12,20,184,10,2.6,6.6,.143,.42,.0027,0),
(.30,.14,24,218,14,1.6,4.7,.132,.38,.0039,1),
(.35,.125,16,248,18,2.3,5.3,.043,.32,.0024,1),
(.29,.11,20,195,13,1.2,6.4,.083,.34,.0014,0),
(.31,.12,22,159,9,1.7,4.5,.092,.47,.0048,1),
(.33,.135,18,173,11,2.4,5.8,.118,.49,.0028,0),
(.40,.15,24,275,20,1.4,4.1,.104,.41,.0037,0),
(.25,.105,16,261,16,2.8,6.8,.059,.44,.0022,1)]
names=['thick_soft','thick_coupled','thin_coupled','thin_weak',
       'steep_weak','steep_coupled','dry_stiff','dry_soft',
       'compliant_coupled','compliant_wet','stiff_wide','stiff_narrow']

SEED = 387451

def specimen(i):
    A,h,n,*m=bank[i]
    rng=np.random.default_rng(SEED+i)
    # Stratify by wall shape. Vary size, stiffness, conductivity and loading.
    size=rng.uniform(max(.90,.25/A,.08/h),min(1.10,.40/A,.16/h))
    c=dict(a0=A*size,b0=(A+h)*size,n=n)
    gain=rng.uniform(.96,1.015)
    m[0]*=gain
    m[1]*=gain
    m[6]=rng.uniform(.0014,.0049)
    m[2:6]=np.array(m[2:6])*rng.uniform(.99,1.01,4)
    trace=np.random.default_rng(157900+i)
    p=(np.linspace(1.35,18.45,15)+trace.uniform(-.31,.31,15))*gain
    if i%3:
        trace.shuffle(p)
    sigma=np.array([.00040,.00085,.005,.000090,.00043])
    ps=[.065,.076,.06,.058,.08,.055][i//2]*gain
    # Periodic pickup across acquisition frames with channel phase lags.
    # Random polarity and amplitude, independent averaged read noise.
    phase=np.arange(15)[:,None]*(2*np.pi/[5,7,9,11][i%4])
    phase+=rng.uniform(-.02,.02)
    z=np.sqrt(2)*np.sin(phase+np.arange(6)*1.2)
    z*=rng.choice([-1,1])*rng.uniform(.985,1.015)
    z+=rng.normal(0,.015,z.shape)
    if rng.integers(2):
        p,z=p[::-1],z[::-1]
    obs=fields(c,m,p)[0]+sigma*z[:,:5]
    d,e=rng.uniform([-.008,-.006],[.008,.006])
    obs[:,:2]+=(d+e*np.linspace(-1,1,15))[:,None]
    # Loss of registration in two separated pressure bands.
    idx=p.argsort()
    faults=idx[[1,2,11,12] if i%2 else [3,4,10,11]]
    direction=rng.choice([-1,1])*np.array([1,-1,1,1,-1])
    obs[faults]+=direction*sigma*rng.uniform(10,19,(4,5))
    readings=obs.tolist()
    for j in faults[:2]:
        readings[j][rng.integers(2,5)]=None
    for j in idx[[6,8]]:
        readings[j][2+i%3]=None
    c.update(pressure=(p+ps*z[:,5].clip(-2.8,2.8)).tolist(),
             sigma=sigma.tolist(),p_std=ps,readings=readings)
    loads=[.95*gain,2.,4.*gain,7.*gain,10.*gain,14.*gain,18.*gain,21.6*gain]
    return c,loads,fields(c,m,loads)

def errors(ref,pred):
    def ratios(x):
        return x[2:]/x[1]
    return [float(np.mean(abs(ratios(pred[1])/ratios(ref[1])-1))),
            float(np.mean(abs(pred[2]/ref[2]-1))),
            *[float(np.mean(abs(a-b))) for a,b in zip(pred[3:],ref[3:])]]
