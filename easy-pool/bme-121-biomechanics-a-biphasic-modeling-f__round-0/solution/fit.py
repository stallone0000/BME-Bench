import numpy as np
from scipy.optimize import least_squares
import wall

def identify(case):
    data=np.array(case['readings'],float)
    N=len(data)
    if N<5:
        return np.array([200,14,2,5,.08,.4,.003,0])
    t=np.linspace(-1,1,N)
    p=np.array(case['pressure'])
    noise=case['p_std']
    lo=np.array([140,6,.8,3,.025,.30,.0013,-.012,-.010])
    hi=np.array([280,22,3,7.5,.15,.52,.005,.012,.010])
    bounds=(np.r_[lo,np.maximum(.8,p-2.8*noise)],np.r_[hi,np.minimum(19,p+2.8*noise)])
    initial=np.r_[.5*(lo+hi),np.clip(p,.8,19)]
    # Use a reduced mesh to locate the coupling and registration losses.
    model=dict(case,n=min(8,case['n']))
    def residual(x):
        order=x[9:].argsort()
        try:
            z=wall.sweep(model,np.r_[x[:7],mode],x[9:][order])[order.argsort()]
        except ArithmeticError:
            return np.full((N,6),1e7)
        h=z[:,-2]-z[:,-3]
        drift=x[7]+t*x[8]
        out=np.c_[drift+np.log(z[:,-3]/case['a0']),
                  drift+np.log(h/(case['b0']-case['a0'])),
                  np.log(-2*np.pi*z[:,-4]),
                  (z[:,model['n']//2]-.5*(z[:,0]+z[:,model['n']]))/h,z[:,-1]]
        return np.c_[np.nan_to_num((out-data)/case['sigma']),(x[9:]-p)/noise]
    def derivative(x):
        # Difference independent load coordinates in a single sweep.
        R=residual(x)
        J=np.zeros((N,6,len(x)))
        J[:,0:2,7]=1/np.array(case['sigma'][:2])
        J[:,0:2,8]=t[:,None]*J[:,0:2,7]
        J[:,2,6]=np.isfinite(data[:,2])/(case['sigma'][2]*x[6])
        for k in [0,1,2,3,4,5,9]:
            y=x.copy()
            keys=k if k<9 else slice(9,None)
            h=2e-6*(hi[k]-lo[k] if k<9 else 1.)
            y[keys]+=h
            d=(residual(y)-R)/h
            if k<9:
                J[:,:,k]=d
            else:
                J[np.arange(N),:,9+np.arange(N)]=d
        return J.reshape(6*N,-1)
    best=[]
    for mode in [0,1]:
        x=initial
        for loss,limit in [('linear',20),('soft_l1',55)]:
            fit=least_squares(lambda w:residual(w).flatten(),x,jac=derivative,
                              bounds=bounds,x_scale='jac',loss=loss,f_scale=1.345,
                              max_nfev=limit,ftol=1e-7)
            x=fit.x
        best.append((fit.cost,mode,x))
    _,mode,x=min(best)
    # Project out individual gauge errors, then rank joint frame omissions
    # by their remaining linearized material and scale residual.
    import itertools
    def rank_frames(x):
        R=residual(x)
        J=derivative(x).reshape(N,6,-1)
        A=np.concatenate([J[:,:,:9],R[:,:,None]],axis=2)
        g=J[:,:,9:].sum(axis=2)
        A-=g[:,:,None]*((g[:,:,None]*A).sum(1)/(g*g).sum(1)[:,None])[:,None,:]
        gram=A.transpose(0,2,1)@A
        lost=np.array(list(itertools.combinations(range(N),4)))
        H=gram.sum(0)-gram[lost].sum(1)
        b=H[:,:9,9]
        cost=H[:,9,9]-(b*np.linalg.solve(H[:,:9,:9]+1e-10*np.eye(9),b[:,:,None])[:,:,0]).sum(1)
        return [np.setdiff1d(np.arange(N),lost[i]) for i in cost.argsort()[:3]]
    candidates=rank_frames(x)
    candidates.append(np.sort(np.argsort(np.linalg.norm(residual(x),axis=1))[:-4]))
    for band in (p.argsort()[4:],p.argsort()[:-4]):
        candidates.append(np.sort(band))
    model=case
    def refit(good,x):
        active=np.r_[np.arange(9),9+good]
        mask=np.c_[np.isfinite(data),np.ones(N,bool)][good]
        def unpack(v):
            z=x.copy()
            z[active]=v[:len(active)]
            return z
        lb,ub=[b[active] for b in bounds]
        clean=least_squares(lambda v:residual(unpack(v))[good][mask],x[active],
            jac=lambda v:derivative(unpack(v)).reshape(N,6,-1)[good][mask][:,active],
            bounds=(lb,ub),x_scale='jac',max_nfev=35)
        return clean.cost,good,unpack(clean.x)
    trials=[]
    for rows in candidates:
        if any(np.array_equal(rows,entry[1]) for entry in trials):
            continue
        trials.append(refit(rows,x))
        if trials[-1][0]<32:
            break
    cost,good,x=min(trials,key=lambda a:a[0])
    active=np.r_[np.arange(9),9+good]
    mask=np.c_[np.isfinite(data),np.ones(N,bool)][good]
    def unpack(v):
        z=x.copy()
        z[active]=v[:len(active)]
        return z
    lb,ub=[b[active] for b in bounds]
    R=residual(x)[good]
    def guess(freq,bend):
        arg=good*freq+bend*(good-7)**2
        design=np.c_[np.sin(arg),np.cos(arg)]
        energy=0.
        phases=[]
        for k in range(6):
            sel=mask[:,k]
            A=design[sel]
            b=-R[sel,k]
            coef=np.linalg.lstsq(A,b,rcond=None)[0]
            energy+=np.sum((A@coef-b)**2)
            phases.append(np.arctan2(coef[1],coef[0]))
        return energy,bend,freq,phases
    fmin,fmax=2*np.pi/11,2*np.pi/5
    _,bend,freq,phases=min(guess(f,b) for f in np.linspace(fmin,fmax,41)
                           for b in np.linspace(-.024,.024,9))
    def angle(v):
        return (good[:,None]-7)**2*v[-9]+good[:,None]*v[-8]+v[-6:]
    def fun(v):
        return (residual(unpack(v))[good]+v[-7]*np.sin(angle(v)))[mask]
    def jac(v):
        J=derivative(unpack(v)).reshape(N,6,-1)[good][mask][:,active]
        a=angle(v)
        d=v[-7]*np.cos(a)
        return np.column_stack([J,((good[:,None]-7)**2*d)[mask],(good[:,None]*d)[mask],np.sin(a)[mask],
                                 (d[:,:,None]*np.eye(6))[mask]])
    def refine(start):
        return least_squares(fun,start,jac=jac,
         bounds=(np.r_[lb,-.025,fmin,1.38,[-10]*6],np.r_[ub,.025,fmax,1.45,[10]*6]),
         x_scale='jac',max_nfev=450,ftol=1e-9)
    ans=refine(np.r_[x[active],bend,freq,1.415,phases])
    if ans.cost > 1e-5:
        # Remove the first-order material, drift and load subspace before
        # phase retrieval. Useful when the gauge phase aliases material bias.
        A=derivative(unpack(x[active])).reshape(N,6,-1)[good][mask][:,active]
        Q=np.linalg.qr(A,mode='reduced')[0]
        def project(M):
            return M-Q@(Q.T@M)
        target=project(-R[mask])
        def profiled(f,b):
            theta=f*good+b*(good-7)**2
            basis=np.c_[np.sin(theta),np.cos(theta)]
            B=(basis[:,None,:,None]*np.eye(6)[None,:,None,:])[mask].reshape(len(target),12)
            B=project(B)
            co=np.linalg.lstsq(B,target,rcond=None)[0]
            return np.linalg.norm(B@co-target),b,f,np.arctan2(co[6:],co[:6])
        _,b,f,phi=min(profiled(f,b) for f in np.linspace(fmin,fmax,45)
                      for b in np.linspace(-.025,.025,13))
        alt=refine(np.r_[x[active],b,f,1.415,phi])
        if alt.cost<ans.cost:
            ans=alt
    # The volumetric parameters can compensate for one another on a
    # narrow stretch range. Restart off the bound, retaining the fitted
    # clock, gauge loads and optical drift. Stop at the readout noise floor.
    for volume in [(10.,1.5,4.5), (18.,2.5,6.)]:
        if ans.cost <= 1e-5:
            break
        start = ans.x.copy()
        start[1:4] = volume
        trial = refine(start)
        if trial.cost < ans.cost:
            ans = trial
    return transfer(case,np.r_[ans.x[:7],mode])

def transfer(case, m):
    """Balance relative mesh errors with a local reduced-order fit."""
    import ctypes as ct
    loads=np.array([.8,2.,4.7,8.1,12.5,16.3,19.6,22.])
    n=case['n']
    op=wall._lib.profile
    op.argtypes=[ct.c_int,ct.c_double,ct.c_double,wall._arr,ct.c_double,wall._arr,wall._arr]
    def features(size, material):
        z=wall.sweep(dict(case,n=size),material,loads)
        data=np.empty((len(loads),size*7))
        for row,p,out in zip(z,loads,data):
            if op(size,case['a0'],case['b0'],material,p,row,out):
                raise ArithmeticError('invalid field')
        q,a,b=z[:,-4:-1].T
        geom=np.log(np.c_[b-a,b+a,b*b-a*a])
        pore=np.cumsum(data[:,size-1::-1],axis=1)[:,::-1]
        phi,radial,hoop=data[:,size:].reshape(len(loads),3,n,-1).mean(axis=-1).transpose(1,0,2)
        return [(geom[2:]-geom[1]).ravel(),np.log(-q),phi.ravel(),
                pore[:,size//n::size//n].ravel(),radial.ravel(),hoop.ravel()]
    target=features(2*n,m)
    base=features(n,m)
    scales=[max(1e-12,np.mean(abs(a-b))) for a,b in zip(base,target)]
    def residual(z):
        return [(a-b)/s for a,b,s in zip(z,target,scales)]
    r=residual(base)
    basis=np.eye(8)[:7]
    step=2.e-6
    cols=[residual(features(n,m*np.exp(step*v))) for v in basis]
    J=[(np.array(col).T-y[:,None])/step for col,y in zip(zip(*cols),r)]
    weights=np.array([2.,2.,1.,2.,1.,1.])
    def stack(blocks):
        return np.concatenate([b*w/np.sqrt(len(b)) for b,w in zip(blocks,weights)])
    # Smooth minimax fit to the six discretization errors.
    from scipy.optimize import minimize
    budget=np.array([.515,.475,.8,.955,1.18,1.19])
    # Favor the fluid fields in the mean while penalizing any single
    # large discrepancy across the full mechanics and transport model.
    priority=np.array([.65,.5,7.45,10.75,.5,2.5])
    _,s,Vt=np.linalg.svd(stack(J),full_matrices=False)
    transform=Vt.T/s
    D=[j@transform for j in J]
    power = 24
    def objective(u):
        f=[]
        g=[]
        for A,b,limit in zip(D,r,budget):
            y=A@u+b
            err=np.hypot(y,.015)
            f.append(err.mean()/limit)
            g.append((y/err)@A/(limit*len(y)))
        f=np.asarray(f)
        return priority@f+np.sum(f**power), (priority+power*f**(power-1))@g

    def solve(start):
        return minimize(objective,start,jac=True,method='BFGS',
                        options={'maxiter':100}).x

    u=solve(np.zeros(7))
    # Correct the linearization error with an actual production sweep.
    # Keep the tangent, shifting its intercept to match this new state.
    observed=residual(features(n,m*np.exp((transform@u)@basis)))
    r=[b-A@u for b,A in zip(observed,D)]
    delta=transform@solve(u)
    return np.clip(m*np.exp(delta@basis),[140,6,.8,3,.025,.30,.0013,0],
                   [280,22,3,7.5,.15,.52,.005,1])
