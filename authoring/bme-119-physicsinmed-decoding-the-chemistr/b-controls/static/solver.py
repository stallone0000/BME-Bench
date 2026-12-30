
import numpy as np
from scipy.integrate import odeint
from water import PATHS
matrix=np.vstack([S,PATHS])
def integrate(y,p,times):
    a=np.r_[p,0.,0.,0.]
    def fun(x,t):
        v=np.r_[x[:15]*1e-6,STATE.cst_sp,1.]
        return matrix @ ((1e6*K.k_values)*np.prod(v[K.reactant_index],axis=1))+a
    def jac(x,t):
        j=np.zeros((18,18))
        j[:,:15]=matrix@mass_action_derivatives(STATE.to_full_molar(np.maximum(x[:15],0)),K)[:,:15]
        return j
    return odeint(fun,np.r_[y,0.,0.,0.],times,Dfun=jac,atol=1e-13,rtol=5e-10,mxstep=30000)
def advance(y,seconds,production):
    end=integrate(y,production,[0,seconds])[-1].clip(0)
    return end[:15],end[15:]
