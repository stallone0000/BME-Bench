import numpy as np
from scipy.spatial.distance import cdist

def design(x):
    z=x/45
    i,j=np.triu_indices(3)
    dist=np.full(len(x),np.inf)
    centers=[]
    idx=0
    for _ in range(70):
        centers.append(x[idx])
        dist=np.minimum(dist,np.linalg.norm(x-x[idx],axis=1))
        idx=dist[:1558].argmax()
    return np.c_[np.ones(len(x)),z,z[:,i]*z[:,j],np.exp(-.5*(cdist(x,centers)/16)**2)]

def smooth(y,k):
    d=np.diff(np.eye(8),n=3,axis=0)[:,1:]
    return np.linalg.solve(np.eye(7)+k*d.T@d,y.reshape(7,-1)).reshape(y.shape)

class CineWarper:
    def forward(self,xyz,faces,labels,phase,quality,basis,period):
        a=design(xyz)
        reg=np.diag(np.r_[np.full(10,.001),np.full(70,.52)])
        u=np.zeros_like(phase)
        for t in range(7):
            for j,p in enumerate(period):
                pred=np.zeros(len(a)) if t==0 else 1.8*u[t-1,:,j]-.8*u[t-2,:,j]
                for scale in [1.3,.65,.45,.4]:
                    y=p*(phase[t,:,j]+np.rint(pred/p-phase[t,:,j]))
                    w=quality[t,:,j]**2/(1+((y-pred)/scale)**2)
                    pred=a@np.linalg.solve((a.T*w)@a+reg,a.T@(w*y))
                u[t,:,j]=pred
        return smooth(u@basis,.48)
