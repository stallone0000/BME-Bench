import numpy as np
from scipy.optimize import least_squares
import wall

def unloaded(case,profile=False):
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
    cached=[]
    def residual(x):
        if cached and cached[0] is model and cached[1]==mode and np.array_equal(cached[2],x):
            return cached[3]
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
        result=np.c_[np.nan_to_num((out-data)/case['sigma']),(x[9:]-p)/noise]
        cached[:]=model,mode,x.copy(),result
        return result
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
    def fit_clock(good,x):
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
        return ans

    _,good,start=min(trials,key=lambda a:a[0])
    ans=fit_clock(good,start)
    if ans.cost>1e-5:
        # Gauge shifts can make a registration fault look like a clean
        # pressure sample. Require a common clock before committing to a mask.
        for rows in candidates:
            if not any(np.array_equal(rows,entry[1]) for entry in trials):
                trials.append(refit(rows,x))
        for _,rows,start in sorted(trials,key=lambda t:t[0]):
            if np.array_equal(rows,good):
                continue
            other=fit_clock(rows,start)
            if other.cost<ans.cost:
                ans=other
            if ans.cost<=1e-5:
                break
    material=np.r_[ans.x[:7],mode]
    if profile:
        # Profile out the gauge, clock and optics. The two experiments only
        # share material parameters, not nuisance coordinates.
        A=ans.jac
        U=np.linalg.qr(A[:,7:],mode='reduced')[0]
        B=np.c_[A[:,:7],ans.fun]
        return material,(B-U@(U.T@B))/.00004
    return material


def trajectory(case, x, assay=False, lag=0, refine=1):
    """Advance stored amount in each material annulus across changes in pore space."""
    import ctypes as ct
    inputs=case['pulses' if assay else 'protocol']
    n=case['n']*refine
    mesh=dict(case,n=n)
    inner,outer=case['a0'],case['b0']
    rm=np.hypot(inner,outer)/np.sqrt(2.)
    area=np.pi*(outer**2-inner**2)
    scale=area*.12
    matrix=area*.5*(1-x[5])
    if not assay:
        op=wall._lib.profile
        op.argtypes=[ct.c_int,ct.c_double,ct.c_double,wall._arr,ct.c_double,wall._arr,wall._arr]
        data=np.empty((len(inputs),n*7))
    captured=np.zeros(2)
    free=np.zeros(2)
    records=[]
    for index,(p,seconds,command) in enumerate(inputs):
        occ=captured/scale
        avg=.5*sum(occ)
        m=x[:8].copy()
        m[[0,1,6]]*=1+.55*avg,1+.9*avg,np.exp(-x[10]*avg)
        m[4]+=.06*(occ[0]-occ[1])
        try:
            row=wall.sweep(mesh,m,[p])[-1]
        except ArithmeticError:
            row=wall.sweep(mesh,m,[p/3,p*2/3,p])[-1]
        q,a,b=row[-4:-1]
        if not assay and op(n,inner,outer,m,p,row,data[index]):
            raise ArithmeticError('profile')
        r=np.linspace(a,b,n+1)
        mid=np.interp(rm,r-row[:n+1],r)
        space=(np.pi*(mid*mid-a*a)-matrix,np.pi*(b*b-mid*mid)-matrix)
        flow=-2*np.pi*q
        pumped=flow*seconds
        content=inputs[index-lag][2] if index>=lag else 0.
        for k in (0,1):
            feed=free[k]+pumped*content
            tau=x[8+k]*seconds
            vol=space[k]+pumped
            gap=scale-captured[k]
            # Solve for the nonnegative outlet concentration.
            d=.5*(vol+tau*(gap-feed))
            content=feed/(d+np.hypot(d,np.sqrt(tau*vol*feed)))
            captured[k]+=gap*(1-1/(1+tau*content))
            free[k]=space[k]*content
        if assay:
            records.append([np.log(a/inner),np.log(flow),content])
        else:
            records.append([b-a,b+a,b*b-a*a,flow,*(captured/scale),content])
    z=np.array(records)
    if assay:
        return z
    fields=data[:,n:].reshape(len(inputs),3,case['n'],-1).mean(axis=3)
    pore=np.cumsum(data[:,n-1::-1],axis=1)[:,::-1]
    return [z[1:,:3]/z[0,:3],z[:,3],z[:,4:],pore[:,refine::refine],fields[:,1],fields[:,2]]


def conditioning(case,base,prior=None):
    obs=np.array(case['detector'])
    best=np.inf
    # The initial log-flow transient is informative about the readout time constant.
    seen=[0,2,4,5,7,9,11,13]
    a0=1-obs[0,0]/trajectory(case,np.r_[base,.012,.012,1.2],True)[0,1]
    # The untreated rates are classified before transfer. Respect their
    # measured ordering even when both detector faults occur early.
    fast=np.array([case['regime'] in (name,'rapid_fixation')
                   for name in ('luminal_capture','outer_capture')])
    lower=np.where(fast,.013,.003)
    upper=np.where(fast,.028,.013)
    init=np.r_[(lower+upper)/2,1.2,np.clip(a0,.14,.47),0.,0.]
    box=(np.r_[lower,.65,.14,-.006,-.006],np.r_[upper,1.7,.47,.006,.006])
    # Filter and offset changes reuse the same physical trajectory.
    from functools import lru_cache
    @lru_cache(maxsize=64)
    def simulate(rates,delay):
        return trajectory(case,np.r_[base,rates],True,delay)
    starts=[]
    for delay in (0,1):
        def residual(w):
            raw=simulate(tuple(w[:3]),delay).copy()
            filtered=np.zeros(3)
            for row in raw:
                filtered+= (1-w[3])*(row-filtered)
                row[:]=filtered
            return raw[seen,1:]+w[4:]-obs
        # Start with bounded offsets and a robust detector loss.
        def fit(start,keep,robust):
            return least_squares(lambda w:residual(w)[keep].ravel(),start,bounds=box,
                x_scale='jac',diff_step=2e-5,loss='soft_l1' if robust else 'linear',
                f_scale=.001,max_nfev=22 if robust else 35,gtol=1e-13,ftol=1e-10)
        trial=fit(init,slice(None),True)
        starts.append((delay,trial.x))
        keep=np.argsort(np.linalg.norm(residual(trial.x),axis=1))[:-2]
        clean=fit(trial.x,keep,False)
        if clean.cost<best:
            best=clean.cost
            kinetic=clean.x[:3]
            optimum=delay,keep,clean.x
        if best<1e-12:
            break
    if best>1e-10:
        # Leverage can hide a corrupted early observation. Compare both arrival
        # times with every pair of dropped samples after a local refit.
        from itertools import combinations
        masks=[]
        for delay,start in starts:
            r=residual(start)
            h=1e-6
            D=np.stack([(residual(start+d)-r)/h for d in np.eye(6)*h],axis=2)
            for lost in combinations(range(len(obs)),2):
                keep=np.delete(np.arange(len(obs)),lost)
                A=D[keep].reshape(-1,6)
                b=-r[keep].ravel()
                delta=np.linalg.lstsq(A,b,rcond=None)[0]
                seed=np.clip(start+delta,*box)
                masks.append((np.linalg.norm(A@(seed-start)-b),delay,keep,seed))
        for _,delay,keep,seed in sorted(masks,key=lambda item:item[0])[:12]:
            clean=fit(seed,keep,False)
            if clean.cost<best:
                best=clean.cost
                kinetic=clean.x[:3]
                optimum=delay,keep,clean.x
            if best<1e-10:
                break
    if best>1e-10:
        # Similar washout curves can conceal a second kinetic minimum.
        # Reverse the contrast between the regions and refit the inliers.
        delay,keep,w=optimum
        for ratio in ([.2,.8],[.8,.2],[.5,.5]):
            start=w.copy()
            start[:2]=lower+(upper-lower)*ratio
            clean=fit(start,keep,False)
            if clean.cost<best:
                best=clean.cost
                kinetic=clean.x[:3]
                optimum=delay,keep,clean.x
            if best<1e-10:
                break
    if prior is None:
        return np.r_[base,kinetic]
    delay,keep,w=optimum
    def joint(v):
        param=np.r_[v[:7],base[7],v[7:10]]
        raw=trajectory(case,param,True,delay)
        memory=np.zeros(3)
        for row in raw:
            memory+= (1-v[10])*(row-memory)
            row[:]=memory
        return np.r_[prior@np.r_[v[:7]-base[:7],1.],
                     (raw[seen,1:]+v[11:]-obs)[keep].ravel()/2e-9]
    # Small, physically scaled differences near the profiled solution.
    v=np.r_[base[:7],w]
    steps=np.maximum(np.abs(v),.001)*1e-7
    for _ in range(3):
        err=joint(v)
        J=np.column_stack([joint(v+d)-err for d in np.diag(steps)])
        v+=steps*np.linalg.lstsq(J,-err,rcond=None)[0]
    return np.r_[v[:7],base[7],v[7:10]]


def transfer(case,x):
    from scipy.optimize import minimize
    fine=trajectory(case,x,refine=2)
    coarse=trajectory(case,x)
    units=[f if i<2 else 1 for i,f in enumerate(fine)]
    denom=[u*max(1e-12,np.abs((v-f)/u).mean()) for v,f,u in zip(coarse,fine,units)]
    def blocks(z):
        return [((v-f)/s).ravel() for v,f,s in zip(z,fine,denom)]
    base=blocks(coarse)
    axes=np.delete(np.eye(11),7,axis=0)
    h=5e-7
    col=[blocks(trajectory(case,x*np.exp(h*direction))) for direction in axes]
    jac=[(np.array(mat).T-r[:,None])/h for mat,r in zip(zip(*col),base)]
    # Fit all holds together. Change coordinates to account for large differences
    # in visibility across the coupled kinetic and elastic parameters.
    # Balance the transport corrections against pressure and hoop stress.
    # A near-invariant radial block should not mask the other five gradients.
    budget=np.array([.66,.54,.605,1.04,2.,.93])
    stacked=np.vstack([j/(b*np.sqrt(len(j))) for j,b in zip(jac,budget)])
    _,s,V=np.linalg.svd(stacked,full_matrices=False)
    mapping=V.T/s
    A=[j@mapping for j in jac]
    def objective(u):
        scores=[]
        grad=[]
        for j,b,r in zip(A,budget,intercept):
            y=j@u+r
            val=np.hypot(y,.002)
            scores.append(val.mean()/b)
            grad.append((y/val)@j/(b*len(y)))
        scores=np.array(scores)
        # Smooth approximation to the maximum normalized discrepancy.
        weights=np.exp(128*(scores-scores.max()))
        return (scores.max()+np.log(weights.sum())/128+.008*scores.sum(),
                (weights/weights.sum()+.008)@grad)
    lo=[140,6,.8,3,.025,.30,.0013,0,.003,.003,.65]
    hi=[280,22,3,7.5,.15,.52,.005,1,.028,.028,1.7]
    u=np.zeros(10)
    actual=base
    previous=u.copy()
    answer=x
    best=np.inf
    for _ in range(5):
        intercept=[r-j@u for r,j in zip(actual,A)]
        u=minimize(objective,u,jac=True,method='BFGS',tol=2e-7).x
        out=np.clip(x*np.exp((mapping@u)@axes),lo,hi)
        # Reconstruct the actual step after enforcing material bounds.
        u=np.linalg.solve(mapping, np.log(np.delete(out,7)/np.delete(x,7)))
        # Accept on the full nonlinear history. Use the observed secant
        # to update the coupled tangent in the whitened coordinates.
        trial=blocks(trajectory(case,out))
        step=u-previous
        if step@step<1e-16:
            break
        for j,new,old in zip(A,trial,actual):
            j+=np.outer(new-old-j@step,step)/(step@step)
        previous=u.copy()
        actual=trial
        intercept=trial
        score=objective(np.zeros_like(u))[0]
        if score<best:
            best,answer=score,out
    return answer


def identify(case):
    if 'pulses' not in case:
        return unloaded(case)
    m,prior=unloaded(case,True)
    return transfer(case,conditioning(case,m,prior))
