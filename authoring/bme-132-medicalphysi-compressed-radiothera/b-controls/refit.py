from strong import fit,solve
import numpy as np
from scipy.optimize import minimize

def refit(c,S,H,W,res):
    A=S.toarray()+H@W+res
    data,H,W=fit(c,S,H,W,res)
    i,j=S.nonzero()
    S.data=data
    x=solve(c,S.toarray()+H@W)
    b,h,w=c['shape']
    y,z=np.indices((h,w))
    y,z=y*2/(h-1)-1,z*2/(w-1)-1
    P=np.kron(np.eye(b),np.stack([y**0,np.exp(-1.8*(y*y+z*z)),z,y]).reshape(4,-1).T)
    G=[]
    for k in range(4):
        v=c['cc']*(c['region']==k)
        G.append(v[:,None]*np.column_stack([np.ones(len(A)),c['xyz']-v@c['xyz']/sum(v)]))
    G=np.hstack(G)
    G/=np.linalg.norm(G,axis=0)
    P/=np.linalg.norm(P,axis=0)
    U=np.column_stack([P*4,x/np.linalg.norm(x)*30])
    E=H@W-A
    def obj(d):
        D=E.copy()
        D[i,j]+=d
        L=G.T@D
        R=D@U
        return .5*((D*D).sum()+120*(L*L).sum()+(R*R).sum()),(D+120*G@L+R@U.T)[i,j]
    out=minimize(obj,data,jac=True,method='L-BFGS-B',bounds=[(0,None)]*len(i),options={'maxiter':120,'ftol':1e-12})
    return out.x,H,W
