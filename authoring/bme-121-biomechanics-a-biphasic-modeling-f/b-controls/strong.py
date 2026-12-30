import numpy as np
import wall
from scipy.optimize import least_squares
from functools import lru_cache

low=np.array([140,6,.8,3,.025,.3,.0013])
span=np.array([280,22,3,7.5,.15,.52,.005])-low
loads=np.array([.8,2.,4.7,8.1,12.5,16.3,19.6,22.])

def transfer(c,m):
    # Equal weighting of normalized field errors with a smooth absolute loss
    def fields(m,r=1):
        n=c['n']*r
        y=wall.sweep(dict(c,n=n),m,loads)
        f=np.empty((8,n,4))
        fn=wall._lib.sample_fields
        fn.argtypes=[wall.ct.c_int,wall.ct.c_double,wall.ct.c_double,wall._arr,
                     wall.ct.c_double,wall._arr,wall._arr]
        for i,p in enumerate(loads):
            if fn(n,c['a0'],c['b0'],m,p,y[i],f[i]):
                raise ArithmeticError()
        q,a,b=y[:,-4:-1].T
        g=np.array([b-a,b+a,b*b-a*a])
        z=f[:,:,1:].reshape(8,-1,r,3).mean(2)
        return [g[:,2:]/g[:,1:2],q,z[:,:,0],f[:,r::r,0],z[:,:,1],z[:,:,2]]
    goal=fields(m,2)
    def diff(m):
        return [(x-y).ravel()/(y.ravel() if k<2 else 1.) for k,(x,y) in enumerate(zip(fields(m),goal))]
    scale=[max(abs(v).mean(),1e-12)*np.sqrt(v.size) for v in diff(m)]
    def norm(m):
        return np.concatenate([v/s for v,s in zip(diff(m),scale)])
    base=norm(m)
    mat=np.vstack([(norm(m+np.r_[v,0])-base)/1e-5 for v in np.eye(7)*span*1e-5]).T
    x=(m[:7]-low)/span
    step=least_squares(lambda u:base+mat@u,np.zeros(7),bounds=(-x,1-x),
                       loss='soft_l1',f_scale=.025,x_scale='jac').x
    return np.r_[low+span*np.clip(x+step,0,1),m[7]]

def identify(c):
    if len(c['pressure'])!=15:
        return [210,14,2,5,.08,.41,.003,0]
    j=np.arange(15)
    t=j/7-1
    n=c['n']
    gauge=np.array(c['pressure'])
    std=c['p_std']
    obs=np.array(c['readings'],float)
    mask=np.isfinite(obs)
    sigma=np.array(c['sigma'])
    a,h=c['a0'],c['b0']-c['a0']
    def fit(mode):
        def material(x):
            return np.r_[low+x[:7]*span,float(mode)]
        @lru_cache(128)
        def predict(params,pressure):
            order=np.argsort(pressure)
            y=wall.sweep(c,np.array(params),np.array(pressure)[order])[np.argsort(order)]
            q,r,b,mid=y[:,-4:].T
            return np.column_stack([np.log(r/a),np.log((b-r)/h),np.log(-2*np.pi*q),
                                    (y[:,n//2]-(y[:,0]+y[:,n])/2)/(b-r),mid])
        def residual(x):
            try:
                val=predict(tuple(material(x)),tuple(gauge+std*x[9:24])).copy()
            except ArithmeticError:
                return np.full((15,6),1e5)
            val[:,:2]+=(.012*x[7]+.010*x[8]*t)[:,None]
            return np.column_stack([x[9:24],np.where(mask,(val-obs)/sigma,0.)])
        def jac(x):
            r=residual(x)
            J=np.zeros((15,6,24))
            for k in range(10):
                y=x.copy()
                y[k:k+1 if k<9 else 24]+=1e-5
                d=(residual(y)-r)/1e-5
                if k==9:
                    J[j,:,9+j]=d
                else:
                    J[:,:,k]=d
            return J
        lo=np.r_[np.zeros(7),-1,-1,np.full(15,-2.8)]
        hi=np.r_[np.ones(9),np.full(15,2.8)]
        def minimize(x,keep,loss):
            return least_squares(lambda x:residual(x)[keep].ravel(),x,
                jac=lambda x:jac(x)[keep].reshape(-1,24),bounds=(lo,hi),loss=loss,
                f_scale=2.,x_scale='jac',max_nfev=24)
        first=minimize(np.r_[np.full(7,.5),np.zeros(17)],j,'soft_l1')
        keep=np.argsort(np.linalg.norm(residual(first.x),axis=1))[:11]
        second=minimize(first.x,keep,'linear')
        # Search a drifting harmonic on the retained frames. Estimate six phases
        # by separate regression before joint bounded nonlinear refinement.
        valid=np.column_stack([np.ones(15,bool),mask])[keep]
        r=residual(second.x)[keep]
        def wave(z):
            return z[0]*np.sin(z[3:]+(z[1]*j+z[2]*(j-7)**2)[:,None])[keep]
        def trial(w,b):
            angle=w*j+b*(j-7)**2
            H=np.column_stack([np.sin(angle),np.cos(angle)])[keep]
            uv=np.linalg.lstsq(H,-r,rcond=None)[0]
            z=np.r_[1.41,w,b,np.arctan2(uv[1],uv[0])]
            return np.linalg.norm((r+wave(z))[valid]),z
        z=min((trial(w,b) for w in np.linspace(2*np.pi/11,2*np.pi/5,22)
               for b in np.linspace(-.025,.025,9)),key=lambda a:a[0])[1]
        def fun(x):
            return (residual(x[:24])[keep]+wave(x[24:]))[valid]
        def fulljac(x):
            z=x[24:]
            W=wave(z)
            D=np.stack([(wave(z+v)-W)/1e-6 for v in np.eye(9)*1e-6],axis=2)
            return np.concatenate([jac(x[:24])[keep],D],axis=2)[valid]
        fit=least_squares(fun,np.r_[second.x,z],jac=fulljac,x_scale='jac',max_nfev=36,
            bounds=(np.r_[lo,1.38,2*np.pi/11,-.025,[-20]*6],np.r_[hi,1.45,2*np.pi/5,.025,[20]*6]))
        return fit.cost,material(fit.x)
    _,m=min([fit(0),fit(1)],key=lambda a:a[0])
    return transfer(c,m)
