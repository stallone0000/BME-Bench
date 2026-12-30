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


def compare(case, material, states, pressure, target):
    def extract(m,x):
        values = [fields(case,m,s,p) for s,p in zip(x,pressure,strict=True)]
        geometry, *rest = map(np.array,zip(*values))
        return [geometry/geometry[1],*rest]
    predicted = extract(material,states)
    truth = extract(*target)
    return np.array([np.mean(np.abs(a[2:]/b[2:]-1)) if i==0 else
                     np.mean(np.abs(a/b-1)) if i==1 else np.mean(np.abs(a-b))
                     for i,(a,b) in enumerate(zip(predicted,truth))])
