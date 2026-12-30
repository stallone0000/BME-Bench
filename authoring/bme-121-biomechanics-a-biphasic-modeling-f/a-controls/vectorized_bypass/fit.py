"""Separate vectorized formulation of the discrete equilibrium certificate."""
import numpy as np
from scipy.optimize import root


def fields(c, m, state, p, certify=True):
    C,K,beta,gamma,slope,phi0,k0,mode = m
    n = c['n']
    u = state[:n+1]
    q,a,b = state[n+1:n+4]
    dx = (b-a)/n
    N = .5+.5*np.array([-1,1])/np.sqrt(3.)
    def lerp(v):
        return v[:-1,None] + np.diff(v)[:,None]*N
    T = 1+slope*(np.arange(n+1)/n-.5)
    def profile(v):
        cache = lerp(v)
        return cache[:,:1]+np.diff(cache,axis=1)*N
    r = a+dx*(np.arange(n)[:,None]+N)
    R = r-lerp(u)
    er = dx/(dx-np.diff(u)[:,None])
    et = r/R
    phi = 1-(1-phi0)/(er*et)
    k = .001*k0*(phi/phi0)**3*((1-phi0)/(1-phi))**2
    lr = er * (profile(1/T) if mode else 1.)
    lt = et*profile(T)
    J = lr*lt
    # Axis order hoop, axial, radial.
    L2 = np.stack([lt*lt,np.ones_like(J),np.broadcast_to(lr**2,J.shape)],axis=-1)
    L2 *= J[:,:,None]**(-2./3)
    E = .5*(L2-1.)
    B = np.array([[.9925,.0749,.0193],[.0749,.418,.0295],[.0193,.0295,.0089]])
    d = E@B
    W = C*np.exp((d*E).sum(axis=-1))/J
    dev = d*L2
    v = np.maximum(J-1,0.)
    bulk = K*np.where(J>1,(beta*gamma*(v+1.e-12)**(gamma-1)+v)*
                      np.exp(beta*(v+1.e-12)**gamma+.5*v*v),.5*(J-1/J))
    stress = W[:,:,None]*(dev-dev.mean(axis=-1,keepdims=True))+bulk[:,:,None]
    sr,st = stress[:,:,2],stress[:,:,0]
    drop = -q*(.5*dx/(r*k)).sum(axis=1)
    residual = np.zeros(n+1)
    body = dx*(st+q/k)
    residual[:-1] += (body*(1-N)-sr*r).mean(axis=1)
    residual[1:] += (body*N+sr*r).mean(axis=1)
    if not certify:
        return residual,drop
    net = drop.sum()
    balance = np.pi*dx*np.sum(r*(1-phi))
    solid0 = np.pi*(c['b0']**2-c['a0']**2)*(1-phi0)
    if not (0<a<b and q<0 and np.all(np.diff(np.linspace(a,b,n+1)-u)>0)
            and np.all(J>0) and np.all((phi>0)&(phi<1)) and np.all(drop>0)
            and abs(balance/solid0-1)<=1e-6 and abs(p-net)<=1.e-7
            and abs(state[-1]-drop[n//2:].sum()/p)<=1.e-7
            and max(abs(u[0]-a+c['a0']),abs(u[-1]-b+c['b0']))<=1.e-8
            and np.max(np.abs(residual))<=1.e-7 and np.isfinite(stress).all()):
        raise ValueError('inadmissible state or balance violation')
    return np.array([b-a,b+a,b*b-a*a]),-2*np.pi*q,phi,np.cumsum(drop[::-1])[::-1][1:],sr,st


def reference(c, m, pressures):
    # Independent reduced system. Condense both radii and the line flux.
    n = c['n']
    states = []
    u = np.zeros(n+1)
    def make(u,q):
        return np.r_[u,q,c['a0']+u[0],c['b0']+u[-1],0.]
    def force(u):
        r0,drop = fields(c,m,make(u,-1.e-4),p,False)
        return fields(c,m,make(u,-1.e-4*p/drop.sum()),p,False)[0]
    for p in pressures:
        result = root(force,u,tol=1.e-11)
        u = result.x
        _,drop = fields(c,m,make(u,-1.e-4),p,False)
        x = make(u,-1.e-4*p/drop.sum())
        x[-1] = drop[n//2:].sum()/drop.sum()
        fields(c,m,x,p)
        states.append(x)
    return np.array(states)



# Pure numerical inversion without the C++ engine. Use every other frame
# as a coarse initial estimate, then all channels in a robust fit.
from scipy.optimize import least_squares

def identify(c):
    p=np.array(c['pressure'])
    order=p.argsort()
    y=np.array(c['readings'],float)
    t=np.linspace(-1,1,len(p))
    def params(x):
        return np.r_[x[:7],mode]
    def loss(x):
        try:
            s=reference(c,params(x),p[index])
        except (ValueError,ArithmeticError):
            return np.full(index.size*5,1e6)
        a,b=s[:,-3],s[:,-2]
        z=np.c_[np.log(a/c['a0']),np.log((b-a)/(c['b0']-c['a0'])),
                np.log(-s[:,-4]*2*np.pi),
                (s[:,c['n']//2]-.5*(s[:,0]+s[:,c['n']]))/(b-a),s[:,-1]]
        z[:,:2]+=(x[7]+t[index]*x[8])[:,None]
        return np.nan_to_num((z-y[index])/c['sigma']).ravel()
    def optimize(x,it):
        return least_squares(loss,x,
              bounds=([140,6,.8,3,.025,.30,.0013,-.012,-.01],
                      [280,22,3,7.5,.15,.52,.005,.012,.01]),
              loss='soft_l1',f_scale=3,x_scale='jac',diff_step=1e-5,max_nfev=it)
    index=order[::2]
    options=[]
    for mode in [0.,1.]:
        res=optimize([200.,12.,2.,5.,.08,.4,.003,0.,0.],10)
        options.append((res.cost,mode,res.x))
    _,mode,x=min(options)
    index=order
    return params(optimize(x,15).x)
