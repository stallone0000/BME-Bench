"""Independent integration and pathway accounting for the verifier."""
import numpy as np
from scipy.integrate import solve_ivp
from water import S, K, STATE, N, PATHS, initial, source
from rates import mass_action_rates, mass_action_derivatives

A = np.vstack([S, PATHS])
def rhs(t, x, q):
    y = x[:N]
    full = STATE.to_full_molar(y)
    r = A @ mass_action_rates(full,K) * 1e6
    r[:N] += q
    if y.min() < 0:
        below = np.flatnonzero(y<0)
        J = S @ mass_action_derivatives(full.clip(0),K)
        r[below] += J[below,below]*y[below]
    return r

def jac(t, x, q):
    out = np.zeros((N+3,N+3))
    out[:,:N] = A @ mass_action_derivatives(STATE.to_full_molar(x[:N].clip(0)),K)[:,:N]
    return out

def integrate(p, dose, oxygen, method='LSODA'):
    y = initial(oxygen,p['ph'])
    states, amounts, speed = [], [], []
    for w, g, d in zip(p['width'],p['gap'],dose,strict=True):
        for dt,r in [(w,d/w),(g,0.)]:
            z = solve_ivp(rhs,(0.,dt),np.r_[y,np.zeros(3)],args=(source(p['let'],r),),
                          jac=jac,method=method,atol=2e-12,rtol=2e-9)
            if not z.success:
                raise ArithmeticError(z.message)
            y = z.y[:N,-1].clip(0)
            states.append(y)
            amounts.append(z.y[N:,-1].clip(0))
            speed.append(1e6*(PATHS @ mass_action_rates(STATE.to_full_molar(y),K)))
    return dict(state=np.array(states),flux=np.array(amounts),speed=np.array(speed))
