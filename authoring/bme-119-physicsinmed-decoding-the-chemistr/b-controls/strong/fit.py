
from ode_functions_solver import integrate,jacobian
from water import initial,source
from scipy.optimize import least_squares

def predict(r,d):
    n=len(d)
    y=initial(r['oxygen'],r['ph'])
    sens=np.zeros((15,n))
    last=np.zeros((4,n+1))
    m=r['memory'][:,None]
    pred=[]
    for i in range(n):
        w=r['width'][i]
        for length,p in [(w,source(r['let'],d[i]/w)),(r['gap'][i],np.zeros(15))]:
            ts=np.r_[0,np.geomspace(min(1e-9,length/100),length,60)]
            curve=integrate(y,p,ts)[:,:15]
            # Implicit midpoint with damped fast modes, on a graded time mesh.
            for dt,a,b in zip(np.diff(ts),curve,curve[1:]):
                J=dt*jacobian(0,(a+b)/2,p)
                R=sens+.45*J@sens
                R[:,i]+=dt*.89028*p
                sens=np.linalg.solve(np.eye(15)-.55*J,R)
            y=curve[-1].clip(0)
            c=[y[1],r['oxygen']-y[0],r['ph']-6+np.log10(y[2]),y[4]]
            grad=np.array([sens[1],-sens[0],sens[2]/(np.log(10)*y[2]),sens[4]])
            last=m*last+(1-m)*(r['mix']@np.column_stack([c,grad]))
            pred.append(last)
    return np.array(pred)

def carrier(x):
    n=len(x)
    t=np.arange(n)-(n-1)/2
    u=2*t/(n-1)
    def design(f,h):
        angle=2*np.pi*f*t+np.pi*h*t*t/(n-1)
        return np.array([np.ones(n),u,u*u,np.cos(angle),np.sin(angle)]).T
    def trial(f,h):
        a=design(f,h)
        b=np.linalg.lstsq(a,x,rcond=None)[0]
        return np.linalg.norm(a@b-x),np.r_[b,f,h,0.]
    _,p=min((trial(f,h) for f in np.linspace(.14,.35,23) for h in np.linspace(-.11,.11,13)),key=lambda pair:pair[0])
    def signal(v):
        a=design(*v[5:7])
        a[:,3:]*=(1+v[7]*u[:,None])
        return a@v[:5]
    fit=least_squares(lambda v:signal(v)-x,p,loss='soft_l1',f_scale=.02)
    return signal(fit.x)

class UnitCell:
    def reconstruct(self,record):
        r=record
        nom=r['nominal']
        n=len(nom)
        d=nom.copy()
        B=np.tile(np.eye(4),(2*n,1))
        B=np.c_[B*1.5,B*np.repeat(np.linspace(-1,1,2*n),4)[:,None]]
        mask=np.isfinite(r['obs']).ravel()
        for step in range(6):
            x=np.log(d/nom)
            P=predict(r,d)
            target=((r['obs']-P[:,:,0])/r['sigma']).ravel()[mask]
            A=(P[:,:,1:]/r['sigma'][None,:,None]).reshape(-1,n)[mask]
            H=np.c_[A,B[mask]]
            prior=carrier(x) if step>=2 else x
            reg=np.diag(np.r_[np.full(n,1/(.014 if step>=2 else .32)),np.ones(8)])
            penalty=reg@np.r_[prior-x,np.zeros(8)]
            weight=np.ones(len(target))
            for _ in range(9):
                J=H*weight[:,None]
                v=np.linalg.solve(J.T@H+reg.T@reg,J.T@target+reg.T@penalty)
                weight=np.minimum(1.,1.6/np.maximum(abs(H@v-target),1e-9))
            d*=np.exp(v[:n].clip(-.8,.8))
            d*=nom.sum()/d.sum()
        return d
