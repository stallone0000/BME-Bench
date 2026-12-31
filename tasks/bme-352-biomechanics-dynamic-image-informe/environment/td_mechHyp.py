import numpy as np
from mech_hyper import physics

class VectorTD:
    def __init__(self, times, tol=1e-10):
        self.nsteps = len(times)
        self.times = times
        self.tol = tol
        self.data = [None]*self.nsteps

    def _find_idx(self, t):
        t_val = float(t)
        for i in range(self.nsteps):
            if abs(t_val - self.times[i]) < self.tol:
                return i
        # Fallback to midpoint logic for integration points
        i = 0
        while i < self.nsteps-1 and 2.0 * t_val > self.times[i] + self.times[i+1]:
            i += 1
        return i

    def store(self, u, t):
        self.data[self._find_idx(t)] = u

    def view(self, t):
        idx = self._find_idx(t)
        return self.data[idx]


class TimeDependentPDEVariationalProblem:
    def __init__(self, times):
        self.times = times
        self.varf = physics

    def solveFwd(self, initial, fields, finite):
        out = VectorTD(self.times)
        u_old = initial
        mat = self.varf.material(fields[:,0])
        for i,t in enumerate(self.times):
            state = self.varf.solve_mechanics(u_old, mat, finite)
            out.store((u_old, state), t)
            if i+1 < len(self.times):
                dt = self.times[i+1]-t
                u_old = self.varf(u_old, state, fields[:,1]+t*fields[:,3],
                                  fields[:,2]+t*fields[:,4], dt)
        return out


def predict(initial, times, fields, finite):
    path = TimeDependentPDEVariationalProblem(times).solveFwd(initial, fields, finite)
    return np.stack([np.concatenate((f[...,None],s[0]),2)
                     for f,s in map(path.view,times[1:])],axis=1)


class MisfitTD:
    def __init__(self, scans):
        self.scans = scans

    def calibrate(self):
        """Return the two sets of parameter scores and finite-strain probability."""
        raise NotImplementedError
