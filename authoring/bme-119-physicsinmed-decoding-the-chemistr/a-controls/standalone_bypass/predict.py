"""Self-contained alternative executable. Only reads table data from the workspace."""
import sys, re, tomllib
import numpy as np
from scipy.interpolate import interp1d
from scipy.constants import elementary_charge, Avogadro
from scipy.integrate import odeint

names = 'O2 H2O2 H3O_plus OH_minus O2_minus HO2 OH_r e_aq H_r H2 HO2_minus O_minus O3_minus O3 HO3 H2O'.split()
N=15
def initial(o,p):
    return np.r_[o,0.,10**(6-p),10**(p-8),np.zeros(11)]
def tokens(side):
    result=[]
    for term in side.split('+'):
        qty,key=re.fullmatch(r'(\d*)\s*(\w+)',term.strip()).groups()
        result.extend([names.index(key)]*int(qty or 1))
    return result
ref=tomllib.load(open('water.toml','rb'))['reactions']
V=np.zeros((N+3,N+1,N+1))
def add(a,b,k):
    diff=(np.bincount(b,minlength=N+1)-np.bincount(a,minlength=N+1))[:-1]
    extra=[a.count(0), int(1 in a and (7 in a or 6 in a)), int(a.count(6)==2)]
    coef=k*(55.5+.006075*25+.000411*25**2+.000001496*25**3+2.619e-9*25**4)**a.count(15)
    dyn=[i for i in a if i!=N]
    i,j=dyn+[N]*(2-len(dyn))
    V[:,i,j]+=np.r_[diff,extra]*coef*10.**(6-6*len(dyn))
for row in ref['acid_base']+ref['equilibrium']:
    a,b=map(tokens,row['reaction'].split('<->'))
    add(a,b,row['k_forward'])
    add(b,a,row['k_backward'])
for row in ref['k_reaction']:
    a,b=map(tokens,row['reaction'].split('->'))
    add(a,b,row['k_value']/(len(a) if len(set(a))==1 else 1))
_c=V[:,N,N]
_L=V[:,:N,N]+V[:,N,:N]
_H=V[:,:N,:N]+V[:,:N,:N].transpose(0,2,1)
data=np.loadtxt('yields.csv',delimiter=',',skiprows=1)
yieldfn=interp1d(data[:,0],data[:,1:],axis=0,kind='quadratic')
def source(let,rate):
    out=np.zeros(N)
    g=yieldfn(let)
    g[-1]=g[0]
    out[[7,8,6,9,1,2]]=g*rate**.89028*.97207704*1e4/elementary_charge/Avogadro
    return out
_B = _H.reshape(-1,N)
_Q = .5*_B

def _coeff(m, production):
    q = _c[:m].copy()
    q[:N] += production
    b = _B[:m*N]
    h = _Q[:m*N]
    l = _L[:m]
    def rhs(y, t):
        x = y[:N]
        return q + (l + (h@x).reshape(m,N)) @ x
    def jac(y, t):
        a = np.zeros((m,m))
        a[:,:N] = l + (b@y[:N]).reshape(m,N)
        return a
    return rhs, jac

def advance(y, seconds, production):
    rhs, jac = _coeff(N+3,production)
    final = odeint(rhs, np.r_[y,np.zeros(3)], [0,seconds], Dfun=jac,
                   atol=1e-12,rtol=2e-10,mxstep=20000)[-1].clip(0)
    return final[:N],final[N:]

def linearize(y, tangent, seconds, production, column):
    """Map log-dose sensitivities with a stiffly damped two-stage step."""
    rhs, jac = _coeff(N,production)
    ts = np.r_[0.,np.geomspace(min(1e-8,seconds*.002),seconds,46)]
    curve = odeint(rhs,y,ts,Dfun=jac,rtol=3e-7,atol=1.e-10,mxstep=8000)
    delta = np.diff(ts)[:,None,None]
    mid = .5*(curve[1:]+curve[:-1])
    jacobians = _L[:N] + (mid@_B[:N*N].T).reshape(-1,N,N)
    eye = np.eye(N)
    gamma = 1.-2.**-.5
    inv = np.linalg.inv(eye - gamma*delta*jacobians)
    ratio = (1.-gamma)/gamma
    step = inv @ (eye + ratio*(inv-eye))
    add = (inv @ (gamma*eye+(1.-gamma)*inv)) @ (delta*(1.-.10972)*production[:,None])
    for T, r in zip(step, add):
        tangent = T@tangent
        tangent[:,column] += r[:,0]
    return curve[-1].clip(0), tangent
# Water cell extension, 2026-12-30. LGPL-3.0-only.
import numpy as np
from scipy.optimize import least_squares

def observe(p, d):
    n = len(d)
    y = initial(p['oxygen'],p['ph'])
    tangent = np.zeros((N,n))
    obs = np.zeros((4,n+1))
    mem = p['memory'][:,None]
    out = []
    for i,(w,g) in enumerate(zip(p['width'],p['gap'])):
        for dt, rate in ((w,d[i]/w),(g,0.)):
            q = source(p['let'], rate)
            y,tangent = linearize(y,tangent,dt,q,i)
            values = [y[1],p['oxygen']-y[0],p['ph']-6+np.log10(y[2]),y[4]]
            deriv = np.array([tangent[1],-tangent[0],tangent[2]/(y[2]*np.log(10)),tangent[4]])
            obs = mem*obs + (1-mem)*(p['mix']@np.column_stack([values,deriv]))
            out.append(obs)
    return np.array(out)

def nuisance(n):
    idx = np.eye(4)[np.arange(8*n)%4]
    u = np.repeat(np.linspace(-1,1,2*n),4)
    return np.column_stack([1.5*idx,u[:,None]*idx])

def weights(r):
    return 1/np.sqrt(1+(r/2.35)**4)

def fit_free(A,b,D):
    n = A.shape[1]
    # Weak pulse-to-pulse regularization, smooth drift, intercept & trend
    u = np.linspace(-1,1,n)
    base = np.column_stack([.13*u,.11*u**2,.19*np.eye(n)])
    M = np.column_stack((A@base,D))
    w = np.ones(len(b))
    for _ in range(10):
        v = np.linalg.solve((M.T*w)@M+np.eye(M.shape[1]), (M.T*w)@b)
        w = weights(M@v-b)
    return base@v[:-8],w

def harmonic(t, f, sweep):
    a = (2*np.pi*t)*f+(np.pi*t*t/(len(t)-1))*sweep
    c,s = np.cos(a),np.sin(a)
    u = 2*t/(len(t)-1)
    return np.stack([.13*u,.11*u*u,.17*c,.17*s,.032*u*c,.032*u*s],axis=1)

def despike(z,mask,score=False):
    # Sum over contiguous corruption intervals in each optical channel.
    # Evidence for a block is integrated over a common signed displacement.
    from scipy.special import ndtr
    r = np.zeros_like(mask,float)
    r[mask] = z
    count = np.vstack([np.zeros(4),np.cumsum(mask,axis=0)])
    totals = np.vstack([np.zeros(4),np.cumsum(r,axis=0)])
    n = len(mask)
    odds = []
    for length in range(1,4):
        size = np.maximum(1,count[length:]-count[:-length])
        center = abs(totals[length:]-totals[:-length])/size
        scale = np.sqrt(size)
        evidence = ndtr((center-4.)*scale)-ndtr((center-14.)*scale)
        odds.append(.5/n*.125*evidence/scale*np.exp(np.minimum(400,.5*size*center**2)))
    front = np.ones((n+1,4))
    back = np.ones_like(front)
    for j in range(1,n+1):
        front[j] = front[j-1]
        back[n-j] = back[n-j+1]
        for m in range(1,min(j,3)+1):
            front[j] += front[j-m]*odds[m-1][j-m]
            back[n-j] += back[n-j+m]*odds[m-1][n-j]
    if score:
        return z@z - 2*np.log(front[-1]).sum()
    return (front[:-1]*back[1:]/front[-1])[mask]

def fit_line(A,b,D,w,mask):
    n = A.shape[1]
    t = np.arange(n)-(n-1)/2
    # Eliminate random effects before scanning the two nonlinear coordinates.
    Z = np.column_stack((.014*A,D))
    X = np.column_stack((A,b))
    F = (X.T*w)@Z
    G = (X.T*w)@X - F@np.linalg.solve((Z.T*w)@Z+np.eye(Z.shape[1]),F.T)
    best = np.inf
    for f in np.arange(.14,.356,.007):
        for drift in np.arange(-.12,.121,.024):
            H = harmonic(t,f,drift)
            rhs = H.T@G[:-1,-1]
            h = np.linalg.solve(H.T@G[:-1,:-1]@H+np.eye(6),rhs)
            loss = -rhs@h
            if loss < best:
                best = loss
                start = [f,drift,*h]
    # The same fractional envelope modulates both quadratures.
    v = np.r_[start[:6],0.,np.zeros(Z.shape[1])]
    u = 2*t/(n-1)
    def model(v):
        H = harmonic(t,*v[:2])
        return H[:,:2]@v[2:4]+(H[:,2:4]@v[4:6])*(1+.17*v[6]*u)
    fits = []
    base = v.copy()
    initial_weights = w.copy()
    # Compare alternate explanations of coherent shifts at the ends of
    # the trace, where dose and readout drift are weakly identifiable.
    for strength in (1.,5.,20.):
        w = initial_weights.copy()
        v = base.copy()
        reg = np.ones(len(v)-2)
        reg[-8:] *= strength
        for it in range(9):
            if it==4:
                reg[:] = 1.
            root = np.sqrt(w)
            def residual(v):
                return np.r_[root*(A@model(v)+Z@v[7:]-b),reg*v[2:]]
            def grad(v):
                H = harmonic(t,*v[:2])
                amp = 1+.17*v[6]*u
                phase = (-H[:,3]*v[4]+H[:,2]*v[5])*amp
                P = np.column_stack((2*np.pi*t*phase,np.pi*t*t*phase/(n-1),
                                     H[:,:2],amp[:,None]*H[:,2:4],.17*u*(H[:,2:4]@v[4:6])))
                J = np.zeros((len(b)+len(v)-2,len(v)))
                J[:len(b)] = root[:,None]*np.column_stack((A@P,Z))
                J[len(b):,2:] = np.diag(reg)
                return J
            v = least_squares(residual,v,jac=grad,method='lm',max_nfev=24).x
            r = A@model(v)+Z@v[7:]-b
            w = weights(r) if it<3 else despike(r,mask)
        fits.append((despike(r,mask,True)+v[2:]@v[2:],model(v)+.014*v[7:7+n]))
    losses,estimates = zip(*fits)
    return np.average(estimates,axis=0,weights=np.exp((np.min(losses)-losses)/2))

class UnitCell:
    def reconstruct(self, record):
        p = record
        nom = p['nominal']
        n = len(nom)
        mask = np.isfinite(p['obs'])
        D = nuisance(n)[mask.ravel()]
        x = np.zeros(n)
        for k in range(5):
            d = nom*np.exp(x)
            d *= nom.sum()/d.sum()
            obs = observe(p,d)
            residual = ((p['obs']-obs[:,:,0])/p['sigma'])[mask]
            A = (obs[:,:,1:]/p['sigma'][None,:,None])[mask]
            A -= A.sum(axis=1,keepdims=True)*(d/d.sum())
            b = residual+A@x
            update,w = fit_free(A,b,D)
            if k >= 1:
                update = fit_line(A,b,D,w,mask)
            change = np.max(abs(x-update))
            x = update.clip(-1.,1.)
            if k>=2 and change<.00025:
                break
        d = nom*np.exp(x)
        return d*(nom.sum()/d.sum())

def standalone(p):
    d=UnitCell().reconstruct(p)
    s=initial(p['target'],p['ph'])
    states,flow,speed=[],[],[]
    for i,(w,g) in enumerate(zip(p['width'],p['gap'])):
        for dt,r in ((w,d[i]/w),(g,0.)):
            s,a=advance(s,dt,source(p['let'],r))
            states.append(s)
            flow.append(a)
            x=np.r_[s,1.]
            speed.append((V[N:]@x)@x)
    return dict(dose=d,state=np.array(states),flux=np.array(flow),speed=np.array(speed))

if __name__=='__main__':
    np.savez(sys.argv[2],**standalone(dict(np.load(sys.argv[1]))))
