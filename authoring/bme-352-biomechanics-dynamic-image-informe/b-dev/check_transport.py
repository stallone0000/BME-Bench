import sys; sys.path.insert(0,'/tests')
import numpy as np, ref_mech as M
from ref_mech import physics, tri, X, Y, N, E
rng=np.random.default_rng(0)
B=3
x=(np.arange(64)%8)*2.; y=(np.arange(64)//8)*2.
u0=np.clip(np.exp(-((x[None]-6-rng.uniform(0,4,(B,1)))**2+(y[None]-7)**2)/12.)*0.9,0,1)
logE=rng.normal(0,0.3,(B,98))
for finite in (False,True):
    mat=physics.material(logE)
    st=physics.solve_mechanics(u0,mat,finite)
    logD=rng.normal(-0.5,0.3,(B,98)); logG=rng.normal(-1.7,.3,(B,98)); dt=2.
    q=physics(u0,st,logD,logG,dt)
    # brute force
    disp,P,J,p,F=st
    J=np.broadcast_to(J,(B,E)); F=[np.broadcast_to(np.asarray(v,float),(B,E)) for v in F]
    for b in range(B):
        A=np.zeros((N,N)); r=np.zeros(N)
        for e in range(E):
            Fm=np.array([[F[0][b,e],F[1][b,e]],[F[2][b,e],F[3][b,e]]])
            FiT=np.linalg.inv(Fm).T
            G=np.stack([X[e],Y[e]])  # 2x64 grad
            Gp=FiT@G
            k=2*J[b,e]*np.exp(logD[b,e])*np.exp(-1.5*p[b,e])
            A+=k*Gp.T@Gp
            for v in tri[e]:
                A[v,v]+=2/3*J[b,e]/dt
                r[v]+=2/3*J[b,e]*(u0[b,v]/dt+np.exp(logG[b,e])*u0[b,v]*(1-u0[b,v]))
        qb=np.clip(np.linalg.solve(A,r),0,1)
        print(finite,b,np.abs(qb-q[b]).max(), 'Jrange',J[b].min(),J[b].max(),'disp max',np.abs(disp[b]).max(),'P',np.abs(P[0][b]).max())
