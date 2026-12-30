"""Joint motion, slice timing and nuisance ridge with robust reweighting.
Infer block labels by Gaussian likelihood for cohort prediction.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator,cg
from static import Conn_gen as Pearson

class Conn_gen(Pearson):
    def coff(self,signal,scan):
        t,v=signal.shape
        B,H=scan['basis'],scan['nuisance']
        l=B.shape[1]
        f=scan['shift']
        F=np.roll(B,-1,axis=0)
        F[-1]=B[-1]
        D=F-B
        rows=np.arange(t*v).repeat(3)
        cols=(scan['index']+v*np.arange(t)[:,None,None]).flatten()
        M=coo_matrix((scan['mix'].flatten(),(rows,cols)),shape=(t*v,t*v)).tocsr()
        def project(x):
            z=x.reshape(-1,v)
            u=B@z[:l]+f*(D@z[:l])
            return (M@u.flatten()).reshape(t,v)+H@z[l:]
        def back(y):
            u=(M.T@y.flatten()).reshape(t,v)
            return np.r_[B.T@u+D.T@(u*f),H.T@y].flatten()
        sd=scan['sigma']
        weight=scan['valid']/sd**2
        x=None
        for c in (8.,5.,3.5,3.,3.,3.):
            w=(M.power(2).T@weight.flatten()).reshape(t,v)
            diag=1+np.r_[(B*B).T@w+2*f*((B*D).T@w)+f*f*((D*D).T@w),(H*H).T@weight].flatten()
            rhs=back(weight*signal)
            shape=(rhs.size,rhs.size)
            op=LinearOperator(shape,lambda z:z+back(weight*project(z)),dtype=float)
            pre=LinearOperator(shape,lambda z:z/diag,dtype=float)
            x,info=cg(op,rhs,x0=x,M=pre,rtol=1e-6,maxiter=250)
            if info: raise ArithmeticError(info)
            err=(project(x)-signal)/sd
            weight=scan['valid']/sd**2/(1+(err/c)**4)
        z=x.reshape(-1,v)[:l]
        lib=scan['library']
        adjusted=.88*lib+.12*np.eye(v)
        precision=np.linalg.inv(adjusted)
        cost=np.linalg.slogdet(adjusted)[1]
        selected=np.empty((l,v,v))
        for k in np.unique(scan['block']):
            ix=scan['block']==k
            loss=cost+((z[ix]@precision)*z[ix]).sum((1,2))/ix.sum()
            selected[ix]=lib[loss.argmin()]
        return B@z,selected
