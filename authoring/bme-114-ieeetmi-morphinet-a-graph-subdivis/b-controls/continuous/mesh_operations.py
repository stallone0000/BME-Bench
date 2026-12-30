import numpy as np
from model.networks import smooth,design
from scipy.linalg import helmert

class MeshOperations:
    def refine(self,xyz,faces,labels,lifted,normal,distance,weight,slab):
        p=design(xyz)
        prior=(p@np.linalg.pinv(p[:1558]))@lifted[:,:1558]
        ids,idx=np.unique(slab,return_inverse=True)
        h=helmert(len(ids)).T[idx]
        a=np.c_[(normal[:,:,None]*p[:,None]).reshape(len(p),-1),
                (normal[:,:2,None]*h[:,None]).reshape(len(p),-1)]
        reg=np.diag(np.r_[np.tile(np.r_[.05,np.full(9,.5),np.full(70,1.5)],3),
                          np.full(2*h.shape[1],.012)])
        result=[]
        for y,w in zip(distance-(normal*prior).sum(-1),weight):
            fit=0.
            for scale in [.9,.32,.17,.14]:
                weights=w/(1+w*((fit-y)/scale)**2)
                coeff=np.linalg.solve((a.T*weights)@a+reg,a.T@(weights*y))
                fit=a@coeff
            result.append(p@coeff[:240].reshape(3,-1).T)
        return smooth(prior+np.array(result),.28)-lifted
