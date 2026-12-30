    def infuse(self, inp, estimates):
        p = self.phys
        obs = self.observer
        prev = self._prev_u_rate
        return command(obs.x,p.u_basal,p.isf_0,kinetics(p),obs.si_hat,
                       obs.si_var,obs.spread,obs.aci,prev)


import math
from numba import njit


@njit
def terminal(z,b,s,kin,dose,tail,n):
    z = physio_step_rk2(z,dose/5,b,5.,s,*kin,1)
    nadir = z[3]
    for k in range(1,n):
        z = physio_step_rk2(z,tail,b,5.,s,*kin,1)
        nadir = min(nadir,z[3])
    return z[3],nadir


@njit
def command(x,b,f,kin,si,var,spread,aci,prev):
    # Receding terminal correction with a rate penalty and a projected
    # suspension trajectory that accounts for delayed action.
    s = f*si
    end,_ = terminal(x,b,s,kin,b*5,b,49)
    moved,_ = terminal(x,b,s,kin,b*5+25/f,b,49)
    grad = max(.33*s,(end-moved)*f/25)
    goal = 116. + min(9.,.23*spread)
    error = (end-goal)*f/grad
    raw = 5*f*b + .24*error
    dose = max(0.,min(48.,.415*raw+.585*prev*5*f))
    if dose < .001:
        return 0.
    floor = 78. + min(22.,.42*spread+.85*aci)
    upper = min(1.28,si+.06+.9*math.sqrt(var))
    z = x.copy()
    z[5] *= .94
    z[6] *= .94
    _,low = terminal(z,b,f*upper,kin,dose/f,0.,45)
    if low<floor:
        _,zero = terminal(z,b,f*upper,kin,0.,0.,45)
        if zero<=floor:
            return 0.
        left,right = 0.,dose
        for _ in range(8):
            mid = (left+right)/2
            _,margin = terminal(z,b,f*upper,kin,mid/f,0.,45)
            if margin>=floor:
                left = mid
            else:
                right = mid
        dose = left
    return dose/(5*f)
