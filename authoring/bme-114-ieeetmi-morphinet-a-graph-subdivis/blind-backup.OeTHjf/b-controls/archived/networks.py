import numpy as np

def design(x):
    x=x/45.
    a,b=np.triu_indices(3)
    return np.column_stack((np.ones(len(x)),x,x[:,a]*x[:,b]))

def smooth(u):
    delta=np.diff(np.eye(8),n=3,axis=0)[:,1:]
    return np.linalg.solve(np.eye(7)+.35*delta.T@delta,u.reshape(7,-1)).reshape(u.shape)

class CineWarper:
    def forward(self,xyz,faces,labels,phase,quality,basis,period):
        X=design(xyz)
        fit=np.zeros_like(phase)
        for t in range(7):
            for j in range(3):
                pred=np.zeros(len(X)) if not t else fit[t-1,:,j].copy()
                if t>=2:
                    pred+=.8*(pred-fit[t-2,:,j])
                for h in range(6):
                    residual=(phase[t,:,j]-pred/period[j]+.5)%1-.5
                    y=pred+period[j]*residual
                    w=quality[t,:,j]**2/(1+(period[j]*residual/max(.7,2.-h))**2)
                    pred=X@np.linalg.solve((X.T*w)@X+1e-6*np.eye(X.shape[1]),X.T@(w*y))
                fit[t,:,j]=pred
        return smooth(fit@basis)
