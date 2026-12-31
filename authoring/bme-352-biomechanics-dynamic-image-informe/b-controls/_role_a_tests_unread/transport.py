import numpy as np
from mech_hyper import lump, diag, N, X, Y

def advance(self, u_old, state, log_D, log_G, dt):
    _,_,J,p,(a,b,c,d) = state
    H_D = np.exp(self.log_H_fixed)
    D_val = np.exp(log_D) * np.exp(-H_D * p)
    # P1 gradient pullback, equal element areas cancel.
    scale = D_val/J
    xx,yy,xy = scale*(d*d+b*b),scale*(a*a+c*c),-scale*(d*c+a*b)
    M = J @ lump
    G = ((J*np.exp(log_G)) @ lump)/M
    rhs = M*(u_old + dt*G*(1.0-u_old)*u_old)
    K = (X.T @ (xx[...,None]*X+xy[...,None]*Y)
         +Y.T @ (xy[...,None]*X+yy[...,None]*Y))
    K[:,diag,diag] += M/dt
    return np.clip(np.linalg.solve(K,(rhs/dt)[...,None])[...,0],0,1)


