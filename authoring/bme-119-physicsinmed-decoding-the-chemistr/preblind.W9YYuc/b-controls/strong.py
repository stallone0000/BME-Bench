from scipy.integrate import odeint
from water import initial,source,N
from ode_functions_solver import derive,jacobian

def simulate(r,d):
    # Implicit Euler sensitivity transport on a logarithmic mesh.
    n=len(d)
    y=initial(r['oxygen'],r['ph'])
    T=np.zeros((N,n))
    signal=np.zeros((4,n+1))
    mem=r['memory'][:,None]
    rows=[]
    for i,(dose,w,g) in enumerate(zip(d,r['width'],r['gap'])):
        for dt,rate in [(w,dose/w),(g,0.)]:
            p=source(r['let'],rate)
            grid=np.r_[0.,np.geomspace(min(1e-8,dt/500),dt,48)]
            if dt>.05:
                from scipy.integrate import solve_ivp
                path=solve_ivp(derive,(0,dt),y,args=(p,),method="Radau",jac=jacobian,t_eval=grid,atol=1e-10,rtol=1e-7).y.T
            else:
                path=odeint(derive,y,grid,args=(p,),Dfun=jacobian,tfirst=True,atol=1e-10,rtol=2e-7,mxstep=10000)
            for h,z in zip(np.diff(grid),path[1:]):
                T[:,i]+=h*.89028*p
                T=np.linalg.solve(np.eye(N)-h*jacobian(0.,z,p),T)
            y=path[-1].clip(0.)
            c=[y[1],r['oxygen']-y[0],r['ph']-6+np.log10(y[2]),y[4]]
            J=np.array([T[1],-T[0],T[2]/(y[2]*np.log(10.)),T[4]])
            signal=mem*signal+(1-mem)*(r['mix']@np.column_stack([c,J]))
            rows.append(signal)
    return np.array(rows)

class UnitCell:
    def reconstruct(self,r):
        nom=r['nominal']
        n=len(nom)
        u=np.linspace(-1,1,n)
        basis=np.column_stack([.13*u,.11*u**2,.17*np.eye(n)])
        mask=np.isfinite(r['obs'])
        intercept=np.tile(np.eye(4),(2*n,1))
        nuisance=np.column_stack([1.5*intercept,intercept*np.repeat(np.linspace(-1,1,2*n),4)[:,None]])[mask.ravel()]
        x=np.zeros(n)
        d=nom.copy()
        for it in range(6):
            a=simulate(r,d)
            resid=((r['obs']-a[:,:,0])/r['sigma'])[mask]
            jac=(a[:,:,1:]/r['sigma'][None,:,None])[mask]
            jac-=np.outer(jac.sum(axis=1),d/d.sum())
            b=resid+jac@x
            M=np.column_stack([jac@basis,nuisance])
            weights=np.ones(len(b))
            for _ in range(14):
                normal=M.T*weights
                v=np.linalg.solve(normal@M+np.eye(M.shape[1]),normal@b)
                weights=1/(1+((M@v-b)/2.8)**2)
            x=basis@v[:-8]
            d=nom*np.exp(x)
            d*=nom.sum()/d.sum()
        return d
