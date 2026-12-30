import numpy as np
from model.networks import design,smooth

class MeshOperations:
    def refine(self,xyz,faces,labels,lifted,normal,distance,weight,slab):
        X=design(xyz)
        D=(X[:,:,None]*normal[:,None,:]).reshape(len(X),-1)
        S=np.eye(np.ptp(slab)+1)[slab-slab.min()]
        A=np.column_stack((D,(S[:,:,None]*normal[:,None,:2]).reshape(len(X),-1)))
        prior=np.diag(np.r_[np.full(3,.24),np.full(9,1.),np.full(18,3.),np.full(A.shape[1]-30,.25)])
        y=distance-(normal*lifted).sum(-1)
        corrections=[]
        for yy,ww in zip(y,weight):
            beta=np.zeros(A.shape[1])
            for h in range(5):
                w=ww/(1+((yy-A@beta)/max(.35,1.-h*.4))**2)
                beta=np.linalg.solve(A.T@(w[:,None]*A)+prior,A.T@(w*yy))
            corrections.append(X@beta[:30].reshape(-1,3))
        return smooth(lifted+corrections)-lifted
