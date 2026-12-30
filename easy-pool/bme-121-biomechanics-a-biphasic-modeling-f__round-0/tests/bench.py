import ctypes as ct
import numpy as np

loads = [.8, 2., 4.7, 8.1, 12.5, 16.3, 19.6, 22.]
axes = 'geometry flux porosity pressure radial hoop'.split()
mean_cap = np.array([.450,.389,.392,1.01,1.26,1.23])
cap = np.array([.627,.592,.598,1.24,1.28,1.51])
families = ['low_cluster','high_cluster','reversals','fast_clock','slow_clock','edge_dropout']
# radius, thickness, resolution, material, period, curvature
design = [
 (.31,.120,18,[201,14,1.9,5.3,.079,.412,.0031,0],7.4,.013),
 (.35,.135,20,[228,16,2.2,5.8,.105,.387,.0024,1],8.7,-.016),
 (.29,.110,16,[183,12,1.7,4.9,.092,.439,.0038,1],6.8,.021),
 (.36,.128,22,[235,17,2.4,6.2,.072,.374,.0021,0],9.3,-.018),
 (.32,.140,24,[211,15,1.6,5.5,.114,.423,.0042,0],8.1,-.023),
 (.34,.115,18,[193,13,2.1,4.8,.061,.392,.0027,1],7.7,.02),
 (.30,.122,20,[218,14,2.3,5.1,.084,.451,.0034,1],5.,.025),
 (.33,.131,16,[197,16,1.8,5.7,.098,.366,.0018,0],5.6,-.022),
 (.315,.112,22,[224,13,2.,5.9,.068,.405,.0029,0],11.,-.025),
 (.345,.143,24,[189,15,1.75,5.2,.116,.434,.0037,1],10.4,.017),
 (.28,.108,18,[208,12,2.15,4.7,.095,.385,.0045,1],6.4,-.014),
 (.37,.146,20,[216,17,1.85,6.,.086,.417,.0026,0],9.8,.022)]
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
    rng=np.random.default_rng(813021+i)
    sigma=np.array([.0004,.00085,.005,.00009,.00043])
    std=[.04,.08,.09,.06,.1,.075][i//2]
    case=dict(a0=a,b0=a+h,n=n,sigma=sigma.tolist(),p_std=std)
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
    for k,row in enumerate([0,1,7,13,14] if i>=10 else rng.choice(j,5,False)):
        case['readings'][row][2+(k+i)%3]=None
    return case,m

def fields(case,m,y=None,stride=1):
    n=case['n']*stride
    if y is None:
        y=solve(dict(case,n=n),m,loads)
    if y.shape!=(8,n+5) or not np.isfinite(y).all():
        raise ValueError('invalid sweep')
    f=np.empty((8,n,4))
    for k,p in enumerate(loads):
        status=lib.check(n,case['a0'],case['b0'],np.array(m,float),p,y[k],f[k])
        if status or not np.isfinite(f[k]).all():
            raise ValueError(f'physical check {status} at {p}')
    q,a,b=y[:,-4:-1].T
    g=np.array([b-a,b+a,b*b-a*a])
    cells=f[:,:,1:].reshape(8,-1,stride,3).mean(axis=2)
    return (g[:,2:]/g[:,1:2],-2*np.pi*q,cells[:,:,0],f[:,stride::stride,0],
            cells[:,:,1],cells[:,:,2])

def errors(x,target):
    return np.array([np.abs(a/b-1 if k<2 else a-b).mean()
                     for k,(a,b) in enumerate(zip(x,target))])
