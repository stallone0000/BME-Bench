import numpy as np
import wall
from scipy.optimize import least_squares
from functools import lru_cache

low=np.array([140,6,.8,3,.025,.3,.0013])
span=np.array([280,22,3,7.5,.15,.52,.005])-low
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
    return adjust(c,calibrate(c,m))

def simulate(c,m,assay=False,lag=0,refine=1):
    n=c['n']*refine
    case=dict(c,n=n)
    A=np.pi*(c['b0']**2-c['a0']**2)
    H=.12*A
    bound=np.zeros(2)
    mobile=np.zeros(2)
    states=[]
    pulse=0.
    commands=c['pulses' if assay else 'protocol']
    for p,d,g in commands:
        if lag:
            pulse,g=g,pulse
        z=bound.mean()/H
        w=m[:8].copy()
        w[0]*=1+.55*z
        w[1]*=1+.9*z
        w[4]+=.06*(bound[0]-bound[1])/H
        w[6]*=np.exp(-m[10]*z)
        try:
            x=wall.sweep(case,w,[p])[0]
        except ArithmeticError:
            x=wall.sweep(case,w,np.linspace(p/5,p,5))[-1]
        q,a,b=x[-4:-1]
        Q=-2*np.pi*q
        r=np.linspace(a,b,n+1)
        mid=np.interp(np.sqrt((c['a0']**2+c['b0']**2)/2),r-x[:n+1],r)
        V=np.pi*np.diff(np.square([a,mid,b]))-(1-m[5])*A/2
        for j in range(2):
            F=Q*d
            total=mobile[j]+F*g
            rate=m[j+8]*d
            u=(V[j]+F)*rate
            v=V[j]+F+rate*(H-bound[j]-total)
            g=(np.sqrt(v*v+4*u*total)-v)/(2*u)
            mobile[j]=V[j]*g
            bound[j]+=(H-bound[j])*rate*g/(1+rate*g)
        if assay:
            states.append([np.log(Q),g])
        else:
            f=np.empty((n,4))
            fn=wall._lib.sample_fields
            fn.argtypes=[wall.ct.c_int,wall.ct.c_double,wall.ct.c_double,wall._arr,
                         wall.ct.c_double,wall._arr,wall._arr]
            if fn(n,c['a0'],c['b0'],w,p,x,f):
                raise ArithmeticError()
            stress=f[:,2:].reshape(-1,refine,2).mean(1)
            states.append(([b-a,b+a,b*b-a*a],Q,[bound[0]/H,bound[1]/H,g],
                           f[refine::refine,0],stress[:,0],stress[:,1]))
    if assay:
        return np.array(states)
    result=list(map(np.array,zip(*states)))
    result[0]=result[0][1:]/result[0][0]
    return result

def calibrate(c,m):
    obs=np.array(c['detector'])
    @lru_cache(128)
    def raw(rates,lag):
        return simulate(c,np.r_[m,rates],True,lag)
    def estimate(lag):
        def residual(y):
            a=y[3]
            x=raw(tuple(y[:3]),lag).copy()
            last=0.
            for row in x:
                last=a*last+(1-a)*row
                row[:]=last
            return x[[0,2,4,5,7,9,11,13]]+y[4:]-obs
        bounds=([.003,.003,.65,.14,-.006,-.006],[.028,.028,1.7,.47,.006,.006])
        rates={'rapid_fixation':[.02,.02],'slow_washout':[.008,.008],
               'outer_capture':[.008,.02],'luminal_capture':[.02,.008]}
        seed=rates[c['regime']]+[1.2,.3,0.,0.]
        first=least_squares(lambda y:residual(y).ravel(),seed,bounds=bounds,
                            loss='soft_l1',f_scale=.001,x_scale='jac',max_nfev=22)
        keep=np.argsort(np.linalg.norm(residual(first.x),axis=1))[:6]
        second=least_squares(lambda y:residual(y)[keep].ravel(),first.x,
                             bounds=bounds,x_scale='jac',gtol=1e-13,max_nfev=20)
        return second.cost,np.r_[m,second.x[:3]]
    return min(map(estimate,[0,1]),key=lambda p:p[0])[1]

W=np.array([.66,.54,.62,1.04,.93])
AX=[0,1,2,3,5]
LO=np.r_[low,0,.003,.003,.65]
HI=np.r_[low+span,1,.028,.028,1.7]
COLS=np.r_[0:7,8:11]

def adjust(c,m):
    # Contract objective: weighted minimax of mean absolute signed discrepancy
    # against the self-simulated 2n-element target, linearised in relative steps.
    from scipy.optimize import linprog
    fine=simulate(c,m,refine=2)
    def diff(x):
        return [(a/b-1 if i<2 else a-b).ravel() for i,(a,b) in enumerate(zip(simulate(c,x),fine))]
    d0=diff(m)
    scale=[w*max(abs(d0[k]).mean(),1e-12) for w,k in zip(W,AX)]
    def vec(x):
        d=diff(x)
        return [d[k]/s for k,s in zip(AX,scale)]
    def worst(r):
        return max(abs(x).mean() for x in r)
    x=m.copy()
    r0=vec(x)
    best=worst(r0)
    for it in range(2):
        Js=[[] for _ in AX]
        for k in COLS:
            y=x.copy(); y[k]*=1.00001
            rk=vec(y)
            for i in range(5):
                Js[i].append((rk[i]-r0[i])/1e-5)
        Js=[np.column_stack(j) for j in Js]
        r=np.concatenate(r0); A=np.vstack(Js); N=r.size; nv=len(COLS)
        I=np.eye(N); Z=np.zeros((N,1))
        Aub=[np.hstack([A,Z,-I]),np.hstack([-A,Z,-I])]; bub=[-r,r]; st=0
        for q in r0:
            row=np.zeros(nv+1+N); row[nv]=-1; row[nv+1+st:nv+1+st+q.size]=1/q.size
            Aub.append(row[None]); bub.append([0.]); st+=q.size
        cost=np.zeros(nv+1+N); cost[nv]=1
        lo=LO[COLS]/x[COLS]-1; hi=HI[COLS]/x[COLS]-1
        res=linprog(cost,A_ub=np.vstack(Aub),b_ub=np.concatenate(bub),
                    bounds=list(zip(lo,hi))+[(None,None)]+[(0,None)]*N,method='highs')
        if res.status!=0:
            break
        y=x.copy(); y[COLS]*=1+res.x[:nv]
        y=np.clip(y,LO,HI)
        try:
            ry=vec(y)
        except ArithmeticError:
            break
        if worst(ry)>=best:
            break
        x,r0,best=y,ry,worst(ry)
    return x
