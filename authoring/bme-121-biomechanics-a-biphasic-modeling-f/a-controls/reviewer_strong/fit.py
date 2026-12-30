import numpy as np
from scipy.optimize import least_squares
import wall

def identify(case):
    data=np.array(case['readings'],float)
    N=len(data)
    t=np.linspace(-1,1,N)
    p=np.array(case['pressure'])
    noise=case['p_std']
    lo=np.array([140,6,.8,3,.025,.30,.0013,-.012,-.010])
    hi=np.array([280,22,3,7.5,.15,.52,.005,.012,.010])
    bounds=(np.r_[lo,np.maximum(.8,p-2.8*noise)],np.r_[hi,np.minimum(19,p+2.8*noise)])
    initial=np.r_[.5*(lo+hi),np.clip(p,.8,19)]
    def residual(x):
        order=x[9:].argsort()
        try:
            z=wall.sweep(case,np.r_[x[:7],mode],x[9:][order])[order.argsort()]
        except ArithmeticError:
            return np.full((N,6),1e7)
        h=z[:,-2]-z[:,-3]
        drift=x[7]+t*x[8]
        out=np.c_[drift+np.log(z[:,-3]/case['a0']),
                  drift+np.log(h/(case['b0']-case['a0'])),
                  np.log(-2*np.pi*z[:,-4]),
                  (z[:,case['n']//2]-.5*(z[:,0]+z[:,case['n']]))/h,z[:,-1]]
        return np.c_[np.nan_to_num((out-data)/case['sigma']),(x[9:]-p)/noise]
    def derivative(x):
        # Difference independent load coordinates in a single sweep.
        R=residual(x)
        J=np.zeros((N,6,len(x)))
        for k in range(10):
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
    # Trim frames by their joint residual, then fit common clock and amplitude.
    good=np.sort(np.argsort(np.linalg.norm(residual(x),axis=1))[:-4])
    active=np.r_[np.arange(9),9+good]
    mask=np.c_[np.isfinite(data),np.ones(N,bool)][good]
    def unpack(v):
        z=x.copy()
        z[active]=v[:len(active)]
        return z
    lb,ub=[b[active] for b in bounds]
    clean=least_squares(lambda v:residual(unpack(v))[good][mask],x[active],
        jac=lambda v:derivative(unpack(v)).reshape(N,6,-1)[good][mask][:,active],
        bounds=(lb,ub),x_scale='jac',max_nfev=40)
    R=residual(unpack(clean.x))[good]
    def guess(freq,curve):
        arg=good*freq+curve*(good-7)**2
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
        return energy,curve,freq,phases
    fmin,fmax=2*np.pi/11,2*np.pi/5
    _,curve,freq,phases=min(guess(w,c) for w in np.linspace(fmin,fmax,61) for c in np.linspace(-.025,.025,13))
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
    ans=least_squares(fun,np.r_[clean.x,curve,freq,1.415,phases],jac=jac,
         bounds=(np.r_[lb,-.025,fmin,1.38,[-10]*6],np.r_[ub,.025,fmax,1.45,[10]*6]),
         x_scale='jac',max_nfev=45,ftol=1e-9)
    return project(case,np.r_[ans.x[:7],mode])

def project(c,m):
    import ctypes as ct
    vec=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    audit=wall._lib.inspect
    audit.argtypes=[ct.c_int,ct.c_double,ct.c_double,vec,ct.c_double,vec,vec]
    loads=[.8,2,4.7,8.1,12.5,16.3,19.6,22]
    def predict(v,ratio):
        n=c['n']*ratio
        z=wall.sweep(dict(c,n=n),v,loads)
        out=np.empty((8,1+11*n))
        for row,p,dest in zip(z,loads,out):
            if audit(n,c['a0'],c['b0'],v,p,row,dest):
                raise ArithmeticError()
        a,b=z[:,-3:-1].T
        g=np.log(np.c_[b-a,b+a,b*b-a*a])
        cells=out[:,1:].reshape(8,n,11)
        pressure=np.cumsum(cells[:,::-1,0],axis=1)[:,::-1][:,ratio::ratio]
        fields=cells[:,:,1:].reshape(8,-1,2*ratio,5).mean(axis=2)
        return [g[2:]-g[1],np.log(-z[:,-4]),fields[:,:,1],pressure,fields[:,:,3],fields[:,:,4]]
    target=predict(m,2)
    nominal=predict(m,1)
    scale=[max(abs(a-b).mean(),1e-12)*np.sqrt(a.size)*w for a,b,w in
           zip(nominal,target,[.45,.389,.392,1.01,1.26,1.23])]
    def residual(logdiff):
        pred=predict(m*np.exp(np.r_[logdiff,0]),1)
        return np.concatenate([((a-b)/s).ravel() for a,b,s in zip(pred,target,scale)])
    # Regularized Gauss-Newton projection in log material coordinates
    x=np.zeros(7)
    for _ in range(2):
        r=residual(x)
        D=np.column_stack([(residual(x+h)-residual(x-h))/2e-6 for h in np.eye(7)*1e-6])
        x+=np.linalg.lstsq(np.vstack([D,1e-2*np.eye(7)]),np.r_[-r,np.zeros(7)],rcond=None)[0]
        x=np.clip(x,np.log([140,6,.8,3,.025,.30,.0013]/m[:7]),
                    np.log([280,22,3,7.5,.15,.52,.005]/m[:7]))
    return np.r_[np.clip(m[:7]*np.exp(x),[140,6,.8,3,.025,.30,.0013],
                          [280,22,3,7.5,.15,.52,.005]),m[7]]
