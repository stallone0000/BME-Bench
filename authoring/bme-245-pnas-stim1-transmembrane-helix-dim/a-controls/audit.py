"""Independent dense absorbing chain, budget LP and barrier regression."""
import sys,json
sys.path[:0]=['/tests','/workspace']
from physics_gen import make_grid_basis,generate_cv_3d,solve_exact_committor,generate_window
from driver import run
from core.rcmodel import geometry,harmonic
from scipy.optimize import linprog
import numpy as np
n,m=21,20
x,phi,*_=make_grid_basis(n,m)
rng=np.random.default_rng(824315)
i,j,d,B,*_=geometry(n,m)
report={}
for width in (.15,.18,.22,.26):
    values=[]
    for center in np.linspace(-.2,.2,11):
        F=2.8*np.exp(-.5*((x-center)/width)**2)+.8*x**2+.7*np.cos(phi)
        cv=generate_cv_3d(rng,n,m,x,phi,rng.uniform(-np.pi,np.pi))
        p=solve_exact_committor(F,np.full((n-1,m),2.),np.full((n,m),2.))
        R=np.zeros((n*m,n*m))
        R[i,j]=2*np.exp((F.ravel()[i]-F.ravel()[j])/2)
        R[j,i]=4/R[i,j]
        flux=R*np.exp(-F.ravel()[:,None])
        np.testing.assert_allclose(flux,flux.T,atol=1e-12)
        P=R[m:-m]/R[m:-m].sum(1,keepdims=True)
        dense=np.linalg.solve(np.eye(len(P))-P[:,m:-m],P[:,-m:].sum(1))
        np.testing.assert_allclose(dense,p[1:-1].ravel(),rtol=0,atol=1e-11)
        c=np.zeros((n*m,4))
        c[i,d]=100*R[i,j]
        c[j,d-1]=100*R[j,i]
        ids=rng.integers(m,n*m-m,3200)
        b=rng.binomial(2,p.ravel()[ids])
        pred=run(cv,np.full((n,m),100.),np.rint(c).astype('int64').reshape(n,m,4),ids,np.column_stack((2-b,b)).astype(float))
        e=np.pad(pred[0]-p[1:-1],((1,1),(0,0)))
        values.append((np.sum(np.diff(e,axis=0)**2)+np.sum((e-np.roll(e,1,1))**2))/((2*n-3)*m))
    report[str(width)]=np.sqrt(np.mean(values))
for g in range(6):
    for k in range(6):
        w=generate_window(rng,g,k)
        p=w['p_int'].ravel()
        lp=linprog(-2*p*(1-p),A_eq=np.ones((1,len(p))),b_eq=[1.],
                   bounds=np.column_stack((np.zeros_like(p),w['cap'])))
        assert lp.success and abs(.25+.5*lp.fun-w['c_star'])<1e-10
G=np.exp(rng.normal(size=len(i)))
T=rng.normal(size=(len(i),4))
_,J=harmonic(B,G,m,T)
numeric=np.column_stack([(harmonic(B,G*np.exp(1e-5*u),m)-harmonic(B,G*np.exp(-1e-5*u),m))/2e-5 for u in T.T])
report['sensitivity_max_error']=np.abs(numeric-J).max()
report['lp_checks']=36
print(json.dumps(report))
