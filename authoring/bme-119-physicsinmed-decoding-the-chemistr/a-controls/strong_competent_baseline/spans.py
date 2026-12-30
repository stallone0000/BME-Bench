# Water cell extension, 2026-12-30. LGPL-3.0-only.

import numpy as np
from scipy.integrate import odeint
from water import PATHS

# On the nonnegative orthant every rate is at most quadratic after
# inserting the constant water concentration. Continue that polynomial
# at internal trial points to avoid kinks in the stiff corrector.
_A = np.vstack((S, PATHS))
_zero = np.zeros(N)
_c = _A @ mass_action_rates(STATE.to_full_molar(_zero),K)*1e6
def _slope(y):
    return _A @ mass_action_derivatives(STATE.to_full_molar(y),K)[:,:N]

_L = _slope(_zero)
# Large basis vectors reduce cancellation against the first order part.
_H = np.stack([(_slope(v*1024)-_L)/1024 for v in np.eye(N)],axis=-1)
_H = .5*(_H+_H.transpose(0,2,1))
_B = _H.reshape(-1,N)
_Q = .5*_B

def _coeff(m, production):
    q = _c[:m].copy()
    q[:N] += production
    b = _B[:m*N]
    h = _Q[:m*N]
    l = _L[:m]
    def rhs(y, t):
        x = y[:N]
        return q + (l + (h@x).reshape(m,N)) @ x
    def jac(y, t):
        a = np.zeros((m,m))
        a[:,:N] = l + (b@y[:N]).reshape(m,N)
        return a
    return rhs, jac

def advance(y, seconds, production):
    rhs, jac = _coeff(N+3,production)
    final = odeint(rhs, np.r_[y,np.zeros(3)], [0,seconds], Dfun=jac,
                   atol=1e-12,rtol=2e-10,mxstep=20000)[-1].clip(0)
    return final[:N],final[N:]

def linearize(y, tangent, seconds, production, column):
    """Map log-dose sensitivities with a stiffly damped two-stage step."""
    rhs, jac = _coeff(N,production)
    ts = np.r_[0.,np.geomspace(min(1e-8,seconds*.002),seconds,46)]
    curve = odeint(rhs,y,ts,Dfun=jac,rtol=3e-7,atol=1.e-10,mxstep=8000)
    delta = np.diff(ts)[:,None,None]
    mid = .5*(curve[1:]+curve[:-1])
    jacobians = _L[:N] + (mid@_B[:N*N].T).reshape(-1,N,N)
    eye = np.eye(N)
    gamma = 1.-2.**-.5
    inv = np.linalg.inv(eye - gamma*delta*jacobians)
    ratio = (1.-gamma)/gamma
    step = inv @ (eye + ratio*(inv-eye))
    add = (inv @ (gamma*eye+(1.-gamma)*inv)) @ (delta*(1.-.10972)*production[:,None])
    for T, r in zip(step, add):
        tangent = T@tangent
        tangent[:,column] += r[:,0]
    return curve[-1].clip(0), tangent
