"""Held-out registered slice cohorts. No input files from the submission."""
import numpy as np
from mech_hyper import x,y,lump,tri,X,Y,N
from td_mechHyp import TimeDependentPDEVariationalProblem

# focus, width, material log offsets, late rate offsets, missingness, motion,
# scanner variance, scheduling
profiles = [
 (4,5,2.1, -.10,-.16,.18, .03,-.03,.12,.28,1.,[1,2,4,6,8]),
 (9,9,2.8, .12,.10,-.12, -.04,.05,.25,.24,1.,[2,3,5,7,9]),
 (7,4,2.5, -.12,.13,.12, -.04,-.03,.18,.30,1.1,[1,3,4,5,8]),
 (4,9,2.7, .11,-.19,.07, .02,.04,.28,.26,.95,[2,4,5,6,9]),
 (8,7,2.3, -.05,.22,-.13, -.05,.08,.18,.26,1.,[1,2,4,6,8]),
 (6,9,3.1, -.14,-.15,.02, .05,-.04,.22,.31,1.1,[1,3,5,6,9]),
 (5,5,2.6, .16,.05,.06, -.02,.03,.25,.30,1.05,[2,4,6,7,9]),
 (10,6,2.2, .04,.13,.18, .03,-.06,.23,.31,1.,[1,2,3,5,8]),
 (7,10,2.7, -.10,.05,-.07, -.05,.06,.25,.25,1.12,[2,3,4,6,9]),
 (5,8,2.4, .14,-.1,.20, -.04,.01,.30,.27,.97,[1,3,4,6,8]),
 (8,5,3.0, -.11,-.05,-.16, .05,.05,.21,.31,1.05,[1,2,3,5,8]),
 (6,7,2.1, .11,-.2,.11, .03,-.02,.20,.28,1.,[2,3,5,6,8])
]


def fields(s,z):
    return s['mean'] + np.einsum('bijk,bk->bij',s['modes'],z)


def replay(s,z,m):
    f = fields(s,z)
    times = s['times']
    path = TimeDependentPDEVariationalProblem(times).solveFwd(s['initial'], f, m)
    obs = []
    for t in times:
        phi,(u,P,J,pressure,_) = path.view(t)
        # For the small-strain branch check the actual displaced mesh as well.
        a,b = u[:,:,0],u[:,:,1]
        det = (1+a @ X.T)*(1+b @ Y.T)-(a @ Y.T)*(b @ X.T)
        if not (np.isfinite(phi).all() and np.isfinite(det).all()
                and np.all(det>=.60) and np.all(det<=1.45)):
            raise ValueError("inadmissible deformation")
        obs.append(np.concatenate((phi[...,None],u),axis=2))
    coeff = np.stack((f[:,0], f[:,1]+t*f[:,3], f[:,2]+t*f[:,4]), axis=1)
    return (np.stack(obs[1:-1],1),phi,u,np.stack(P,2),coeff)


def generate(rng, k, B=112):
    cx,cy,w,st,d,g,sd,sg,miss,motion,noise,schedule = profiles[k]
    times = np.array([0]+schedule,dtype=float)
    r = rng.standard_normal
    def col(scale):
        return scale*r((B,1))
    def lesion(cx,cy,w):
        a = rng.uniform(-np.pi,np.pi,(B,1))
        dx,dy = x-cx,y-cy
        return np.exp(-.5*(((dx*np.cos(a)+dy*np.sin(a))/w)**2+
                            ((dx*np.sin(a)-dy*np.cos(a))/(.79*w))**2))
    core = lesion(cx+col(.65),cy+col(.65),w*rng.uniform(.93,1.1,(B,1)))
    extra = lesion(cx+col(2.7),cy+col(2.7),1.7)
    initial = np.minimum(.95,core*rng.uniform(.68,.91,(B,1))+extra*(.17+.08*(k%3)))
    xi,yi = (lump @ x-7)/7,(lump @ y-7)/7
    mean = np.array([-.1562+st,-.50+d,-1.73+g,sd,sg])[None,:,None]+(
        (initial @ lump.T)[:,None,:]*np.array([-.15,.11,.13,0.,0.])[None,:,None])
    modes = np.zeros((B,5,len(xi),16))
    for j,sigma in enumerate((.13,.25,.19)):
        ang = col(2.)
        v = xi*np.cos(ang)+yi*np.sin(ang)
        l = yi*np.cos(ang)-xi*np.sin(ang)
        modes[:,j,:,4*j:4*j+4] = sigma*np.stack(
            (np.ones_like(v),np.sin(2*v),np.sin(2*l),np.cos(3*v)*np.cos(3*l)),2)
    for j in range(2):
        modes[:,3+j,:,12+2*j] = .038
        modes[:,3+j,:,13+2*j] = .035*np.sin(2*(xi if j else yi)+col(1.))
    s = dict(times=times,initial=initial,mean=mean,modes=modes)
    z = r((B,16)).clip(-2.35,2.35)
    branch = rng.permutation(B)%2
    truth = tuple(np.where(branch.reshape((B,)+(1,)*(v.ndim-1)),v,u)
                  for u,v in zip(replay(s,z,False),replay(s,z,True)))
    # Simultaneous drift, registration error, receive field and line loss.
    shape = (B,4,N,3)
    sig = rng.uniform(.8,1.2,(B,4,1,3))*[.006,.0025,.0025]*noise
    basis = np.zeros(shape+(22,))
    for j in range(4):
        p = 4*j
        basis[:,j,:,0,p] = .033*initial+.011
        basis[:,j,:,0,p+1] = .013
        for c in (0,1):
            grad = np.gradient(initial.reshape(B,8,8),2.,axis=2-c).reshape(B,N)
            basis[:,j,:,0,p+2+c] = .21*grad
            basis[:,j,:,c+1,p+2+c] = .018
    for j in range(6):
        pattern = np.cos(x*col(.34)+y*col(.34)+col(3))
        basis[...,16+j] = (pattern[:,None,:,None]*r((B,1,1,3))*[.012,.005,.005]*
                            np.linspace(.5,1.2,4)[None,:,None,None])
    obs = truth[0] + (basis @ r((B,1,1,22,1)))[...,0] + sig*r(shape)
    # Partially coherent gross errors on 2x2 acquisition tiles. One or
    # both data types may be damaged, independently of channel dropout.
    tile = (x//4+4*(y//4)).astype(int)
    bad = rng.random((B,4,16,1)) < motion+.065
    typ = rng.random((B,4,16,1))
    mask = bad & np.concatenate((typ<.8,typ>.2,typ>.2),3)
    err = r((B,4,16,3))*rng.uniform(3.5,10,(B,4,16,1))
    obs += sig*mask[:,:,tile]*(err[:,:,tile]+.45*r(shape))
    obs[rng.random(shape)<miss] = np.nan
    period = rng.uniform(.045,.085,(B,4,1,2))*np.where(rng.random((B,4,N,2))<.35,9.,1.)
    obs[...,1:] -= period*np.floor(obs[...,1:]/period+.5)
    s.update(data=obs,design=basis,sigma=sig,period=period)
    return s,truth
