import numpy as np
from itertools import combinations_with_replacement

def polynomial(x):
    z=x/40
    return np.column_stack([np.prod(z[:,idx],axis=1)
        for degree in range(5) for idx in combinations_with_replacement(range(3),degree)])

def filter_time(y,alpha):
    d=np.diff(np.eye(len(y)+1),3,axis=0)[:,1:]
    return np.linalg.solve(np.eye(len(y))+alpha*d.T@d,y.reshape(len(y),-1)).reshape(y.shape)

class CineWarper:
    def forward(self,xyz,faces,labels,phase,quality,basis,period):
        A=polynomial(xyz)
        u=np.zeros_like(phase)
        for t in range(len(u)):
            prev=u[t-1] if t else np.zeros_like(u[0])
            pred=prev+.9*(prev-u[t-2]) if t>=2 else prev.copy()
            for cutoff in [2.,1.4,1.,.8,.7]:
                diff=period*((phase[t]-pred/period+.5)%1-.5)
                w=quality[t]**2/np.sqrt(1+(diff/cutoff)**2)**3
                for j in range(3):
                    AT=A.T*w[:,j]
                    pred[:,j]=A@np.linalg.solve(AT@A+.002*np.eye(A.shape[1]),AT@(pred[:,j]+diff[:,j]))
            u[t]=pred
        return filter_time(u@basis,.15)
