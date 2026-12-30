import numpy as np
from model.networks import polynomial, filter_time

class MeshOperations:
    def refine(self,xyz,faces,labels,lifted,normal,distance,weight,slab):
        P=polynomial(xyz)
        n=len(xyz)-3*len(faces)//8
        prior=np.einsum('il,lj,tjk->tik',P,np.linalg.pinv(P[:n]),lifted[:,:n],optimize=True)
        strip=np.eye(np.ptp(slab)+1)[slab-slab.min()]
        D=(normal[:,:,None]*P[:,None]).reshape(len(P),-1)
        S=(normal[:,:2,None]*strip[:,None]).reshape(len(P),-1)
        A=np.column_stack([D,S])
        reg=np.diag(np.r_[np.tile(np.repeat([.18,1.,3.,6.,10.],[1,3,6,10,15]),3),np.full(S.shape[1],.22)])
        offsets=[]
        for target,conf in zip(distance-(normal*prior).sum(-1),weight):
            fit=np.zeros(len(P))
            for scale in [.9,.4,.25,.2,.2]:
                w=conf/(1+((target-fit)/scale)**2)
                coeff=np.linalg.solve((A.T*w)@A+reg,A.T@(w*target))
                fit=A@coeff
            offsets.append(P@coeff[:D.shape[1]].reshape(3,-1).T)
        return filter_time(prior+np.asarray(offsets),.22)-lifted
