import numpy as np
from engine import simulate,optParams

def fit(case):
    # One linearization around nominal parameters, nominal instrument clocks.
    # Weighted ridge with iteratively reweighted large deviations.
    def output(z):
        y=simulate(optParams(case['base'],z),case['init'])[1]
        return np.array([np.interp(t,np.arange(1,97),y[:,i])
                         for i,t in enumerate(case['time'])])/case['sigma'][:,None]
    y=output(np.zeros(11))
    b=case['value']/case['sigma'][:,None]-y
    good=np.isfinite(b)
    b=b[good]
    J=np.array([((output(dx*.001)-y)/.001)[good] for dx in np.eye(11)]).T
    z=np.zeros(11)
    for _ in range(10):
        w=1/np.hypot(1,(J@z-b)/5)
        z=np.linalg.solve((J.T*w)@J+750*np.eye(11),J.T@(w*b))
        z=np.clip(z,-.30,.30)
    return z
