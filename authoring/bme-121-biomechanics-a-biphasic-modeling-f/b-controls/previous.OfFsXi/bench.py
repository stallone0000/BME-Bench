import ctypes as ct
import numpy as np

SEED = 418351
axes = 'geometry flux uptake pressure radial hoop'.split()
mean_cap = np.array([.672,.457,.534,1.30,1.205,1.37])
cap = np.array([
    [.960,.688,.776,1.76,1.27,1.51],
    [.640,.460,.516,1.20,1.26,1.32],
    [.644,.446,.504,1.19,1.27,1.38],
    [.900,.655,.737,1.67,1.26,1.69]])
families = ['luminal_capture','outer_capture','rapid_fixation','slow_washout']
# Matched pair per regime. Rates are per second and per unit concentration.
kinetics = [
 [.018,.005,.94], [.022,.008,1.34],
 [.006,.023,1.47], [.007,.017,.89],
 [.019,.021,1.44], [.023,.017,1.17],
 [.005,.008,1.08], [.008,.005,1.42]]
# radius, thickness, resolution, material, period, curvature
design = [
 (.31,.120,18,[201,14,1.9,5.3,.079,.412,.0031,0],7.4,.013),
 (.35,.135,20,[228,16,2.2,5.8,.105,.387,.0024,1],8.7,-.016),
 (.29,.110,16,[183,12,1.7,4.9,.092,.439,.0038,1],6.8,.021),
 (.36,.128,22,[235,17,2.4,6.2,.072,.374,.0021,0],9.3,-.018),
 (.32,.140,24,[211,15,1.6,5.5,.114,.423,.0042,0],8.1,-.023),
 (.34,.115,18,[193,13,2.1,4.8,.061,.392,.0027,1],7.7,.02),
 (.30,.122,20,[218,14,2.3,5.1,.084,.451,.0034,1],5.,.025),
 (.33,.131,16,[197,16,1.8,5.7,.098,.366,.0018,0],5.6,-.022)]
arr = np.ctypeslib.ndpointer(dtype='float64', flags='C_CONTIGUOUS')

def bind(path):
    global lib
    lib=ct.CDLL(str(path))
    common=[ct.c_int,ct.c_double,ct.c_double,arr]
    lib.sweep.argtypes=common+[ct.c_int,arr,arr]
    lib.check.argtypes=common+[ct.c_double,arr,arr]

def solve(case,m,p):
    n=case['n']
    y=np.empty((len(p),n+5))
    code=lib.sweep(n,case['a0'],case['b0'],np.array(m,float),len(p),np.array(p,float),y)
    if code or not np.isfinite(y).all():
        raise ValueError(f'reference failure {code}')
    return y

def specimen(i):
    a,h,n,m,T,B=design[i]
    rng=np.random.default_rng(SEED+i)
    a,h=np.array([a,h])*rng.uniform(.996,1.004,2)
    m=np.r_[np.array(m[:7])*rng.uniform(.992,1.008,7),m[7]]
    kin=np.array(kinetics[i])*rng.uniform(.975,1.025,3)
    T=rng.uniform(max(T-.35,5),min(T+.35,11))
    sigma=np.array([.0004,.00085,.005,.00009,.00043])
    std=[.04,.08,.09,.10][i//2]
    case=dict(a0=a,b0=a+h,n=n,regime=families[i//2],sigma=sigma.tolist(),p_std=std)
    j=np.arange(15)
    p=(np.linspace(1.35,18.45,15)+rng.uniform(-.32,.32,15))*rng.uniform(.962,1.012)
    order=rng.permutation(j) if i>=4 else (j if i%2==0 else j[::-1])
    y=solve(case,m,p)[order]
    q,r,b,mid=y[:,-4:].T
    z=np.column_stack([p[order],np.log(r/a),np.log((b-r)/h),np.log(-2*np.pi*q),
                       (y[:,n//2]-(y[:,0]+y[:,n])/2)/(b-r),mid])
    z[:,1:3]+=((-1)**i*.011+(-1)**(i//2)*.0098*(j/7-1))[:,None]
    theta=(-1)**i*2*np.pi*j/T+B*(j-7)**2
    err=rng.uniform(1.38,1.45)*np.sin(theta[:,None]+rng.uniform(0,2*np.pi,6))
    err+=rng.normal(0,.00004,err.shape)
    err[:,0]=err[:,0].clip(-2.8,2.8)
    bad=np.argsort(order)[:4] if i<2 else np.argsort(order)[-4:] if i<4 else rng.choice(j,4,False)
    err[bad,1:]+=rng.choice([-1,1],5)*rng.uniform(10,19,(4,5))
    z+=err*np.r_[std,sigma]
    case.update(pressure=z[:,0].tolist(),readings=z[:,1:].tolist())
    for k,row in enumerate(rng.choice(j,5,False)):
        case['readings'][row][2+(k+i)%3]=None
    truth=np.r_[m,kin]
    # Independent conditioning run. The injector and detector have different clocks.
    cal=np.array([[6,15,9,18,5,12,17,4,14,8,19,7,16,10],
                  [27,36,32,29,45,28,33,41,26,39,34,42,23,36],
                  [1,.35,0,0,.8,1,0,.4,0,1,0,0,.65,0]],float).T
    cal[:,:2]*=rng.uniform(.93,1.07,(len(cal),2))
    delay=int(rng.integers(2))
    actual=cal.copy()
    if delay:
        actual[:,2]=np.r_[0.,cal[:-1,2]]
    raw=cycle(case,truth,actual,calibration=True)
    alpha=rng.uniform(.14,.47)
    signal=np.zeros(2)
    for row in raw:
        signal=alpha*signal+(1-alpha)*row
        row[:]=signal
    raw=raw[[0,2,4,5,7,9,11,13]]
    raw+=rng.uniform(-.006,.006,2)+rng.normal(0,2e-9,raw.shape)
    raw[rng.choice(len(raw),2,False)]+=rng.choice([-1,1],(2,2))*rng.uniform(.014,.035,(2,2))
    case.update(pulses=cal.tolist(),detector=raw.tolist())
    # Public protocol input, separate from the observations.
    path=np.array([[2,12,20,6,16,4,21,10,2,18,8,22,5,14,2,19],
                   [31,28,47,38,26,22,35,44,28,52,37,42,36,32,42,35],
                   [0,1,.8,0,0,1,1,0,.2,0,1,0,0,0,.85,0]],float).T
    path[1:,0]*=rng.uniform(.955,.985,(15,))
    path[:,1]*=rng.uniform(.95,1.05,len(path))
    if i%2:
        path[1:,2]=path[:0:-1,2]
    case['protocol']=path.tolist()
    return case,truth

def cycle(case,m,steps=None,stride=1,calibration=False,response=None):
    if steps is None:
        steps=case['protocol']
    n=case['n']*stride
    geom=dict(a0=case['a0'],b0=case['b0'],n=n)
    # Material partition fixed in the reference wall.
    area=np.pi*(case['b0']**2-case['a0']**2)
    cut=np.sqrt((case['b0']**2+case['a0']**2)/2)
    capacity=area*.12
    bound=np.zeros(2)
    mobile=np.zeros(2)
    injected=collected=0.
    recorded=[]
    for p,dt,cin in steps:
        sat=bound/capacity
        z=sat.mean()
        mat=m[:8].copy()
        mat[0]*=1+.55*z
        mat[1]*=1+.9*z
        mat[4]+=.06*(sat[0]-sat[1])
        mat[6]*=np.exp(-m[10]*z)
        if response is None:
            y=solve(geom,mat,[p/3,2*p/3,p])[-1]
        else:
            y=np.ascontiguousarray(response(geom,mat,p),dtype=float)
        if y.shape!=(n+5,) or not np.isfinite(y).all():
            raise ValueError('invalid state')
        f=np.empty((n,4))
        status=lib.check(n,geom['a0'],geom['b0'],mat,p,y,f)
        if status or not np.isfinite(f).all():
            raise ValueError(f'physical check {status} at {p}')
        q,a,b=y[-4:-1]
        r=np.linspace(a,b,n+1)
        split=np.interp(cut,r-y[:n+1],r)
        pores=np.pi*np.diff(np.square([a,split,b]))-area*(1-m[5])/2
        if min(pores)<=0:
            raise ValueError('pore space')
        volume=-2*np.pi*q*dt
        injected+=cin*volume
        c=cin
        for k in range(2):
            # Conservation and implicit saturable binding give one positive root.
            available=mobile[k]+volume*c
            v=pores[k]+volume
            rate=dt*m[8+k]
            bcoef=v+rate*(capacity-bound[k]-available)
            c=2*available/(bcoef+np.sqrt(bcoef**2+4*v*rate*available))
            uptake=(capacity-bound[k])*rate*c/(1+rate*c)
            mobile[k]=pores[k]*c
            bound[k]+=uptake
            if not (mobile[k]>=0 and uptake>=0 and bound[k]<=capacity):
                raise ValueError('binding')
        collected+=c*volume
        if not abs(injected-collected-sum(bound+mobile))<=1e-10:
            raise ValueError('mass')
        if calibration:
            recorded.append([np.log(-2*np.pi*q),c])
        else:
            cells=f[:,2:].reshape(-1,stride,2).mean(axis=1)
            recorded.append(([b-a,b+a,b*b-a*a],-2*np.pi*q,
                             np.r_[bound/capacity,c],f[stride::stride,0],*cells.T))
    if calibration:
        return np.array(recorded)
    fields=list(map(np.array,zip(*recorded)))
    fields[0]=fields[0][1:]/fields[0][0]
    return fields

def errors(x,target):
    return np.array([np.abs(a/b-1 if k<2 else a-b).mean()
                     for k,(a,b) in enumerate(zip(x,target))])
