import numpy as np
from scipy.integrate import odeint
from water import PATHS
def advance(y,seconds,production):
    matrix=np.vstack([S,PATHS])
    q=np.r_[production,0.,0.,0.]
    def fun(z,t):
        return q+matrix@(1e6*mass_action_rates(STATE.to_full_molar(z[:N]),K))
    def grad(z,t):
        a=np.zeros((18,18))
        a[:,:N]=matrix@mass_action_derivatives(STATE.to_full_molar(z[:N]),K)[:,:N]
        return a
    if seconds>.05:
        from scipy.integrate import solve_ivp
        sol=solve_ivp(lambda t,z:fun(z,t),(0,seconds),np.r_[y,0.,0.,0.],method="Radau",jac=lambda t,z:grad(z,t),atol=5e-13,rtol=1e-9)
        assert sol.success
        return sol.y[:N,-1].clip(0),sol.y[N:,-1].clip(0)
    z=odeint(fun,np.r_[y,0.,0.,0.],[0.,seconds],Dfun=grad,rtol=1e-9,atol=3e-13,mxstep=10000)[-1]
    return z[:N].clip(0),z[N:].clip(0)
