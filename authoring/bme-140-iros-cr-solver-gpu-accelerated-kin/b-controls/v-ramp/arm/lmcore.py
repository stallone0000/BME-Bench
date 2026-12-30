"""Private Role-B reference planners (never shipped in the task).
mode 'ramp'  : competent single-start full-horizon LM from the public ramp.
mode 'cont'  : same LM, initialised by collision-aware time continuation from
               the start (and from the goal backwards), multi-start selection.
"""
import numpy as np
from scipy.linalg import solve
from .tdcr_robot import TDCRRobot as Robot

DT = .1
ROUTE = Robot.tendon_positions            # (2,3)
LIM = dict(P=.795, R=.67, V=1.13, A=2.95, J=12.85)


def unit(x):
    return np.stack((np.cos(x), np.sin(x)), -1)


class Planner:
    def __init__(self, c, mode='ramp', obs_margin=.3, self_margin=.25, self_term=True,
                 scen=(0, 1, 2), swept=True, motor_w=.45):
        self.c = c
        self.mode = mode
        self.n = n = len(c['position'])
        self.om, self.sm = obs_margin, self_margin
        self.self_term, self.swept = self_term, swept
        self.scen = list(scen)
        L = np.repeat(c['lag'], 2, axis=-1).reshape(3, n*8)
        G = c['gain']
        M = np.zeros((3, n*8, n*8))
        for s in range(3):
            for k in range(n):
                p = max(k-1, 0)
                for j in range(4):
                    r = slice(k*8+2*j, k*8+2*j+2)
                    l = c['lag'][s, k, j]
                    M[s, r, r] += (1-l)*G[s, k, j]
                    M[s, r, p*8+2*j:p*8+2*j+2] += l*G[s, k, j]
        self.M = M[self.scen]
        self.bias = c['bias'][self.scen].reshape(len(self.scen), -1)
        rout = np.kron(np.tri(4), -ROUTE.T)               # lengths jac (12,8)
        self.D = [np.kron(np.diff(np.eye(n), k, axis=0)/DT**k, rout) for k in (1, 2, 3)]
        self.smooth = np.vstack([d/LIM[x] for d, x in zip(self.D, 'VAJ')])*motor_w
        dest = np.concatenate([c['rotation'], c['position'][..., None]], axis=2)
        self.dest = dest
        self.scale = np.array([180/np.pi/LIM['R']/np.sqrt(2)]*3 + [1/LIM['P']])
        self.pairs = np.array([(i, j) for i in range(37) for j in range(i+3, 37)]).T

    # ---------------------------------------------------------------- model
    def realized(self, x):
        return (np.einsum('sab,b->sa', self.M, x.ravel()) + self.bias).reshape(len(self.scen), self.n, 4, 2)

    def residual(self, x, w, jac):
        n, S = self.n, len(self.scen)
        q = self.realized(x)
        T = Robot.forward_kinematics(q)
        err = (T[:, :, -1, :3, :] - self.dest)*self.scale
        r = [self.smooth @ x.ravel(), err.ravel()]
        J = []
        free = slice(8, n*8-8)
        if jac:
            eps = 1e-6
            pert = Robot.forward_kinematics(q[None] + eps*np.eye(8).reshape(8, 1, 1, 4, 2))
            d = np.moveaxis((pert - T)/eps, 0, -1)           # (S,n,37,4,4,8)
            tip = (d[:, :, -1, :3]*self.scale[:, None]).reshape(S, n, 12, 8)
            Mk = self.M.reshape(S, n, 8, n*8)
            J.append(self.smooth[:, free])
            J.append(np.einsum('stij,stjb->stib', tip, Mk).reshape(S*n*12, n*8)[:, free])
        if w:
            for mat, bound in zip(self.D[:2], (3.83-.08, 13.95-.25)):
                y = mat @ x.ravel()
                act = abs(y) > bound
                r.append(w*(y - np.clip(y, -bound, bound))[act])
                if jac: J.append(w*mat[act][:, free])
            I = np.eye(n*8)
            for states, maps in ((x[None], I[None]), (q, self.M)):
                size = np.linalg.norm(states, axis=-1)
                ss, kk, ll = np.where(size > 1.76)
                if len(ss):
                    r.append(w*10*(size[ss, kk, ll] - 1.76))
                    if jac:
                        mm = maps.reshape(len(maps), n, 4, 2, n*8)[ss, kk, ll]
                        g = states[ss, kk, ll]/size[ss, kk, ll, None]
                        J.append(w*10*np.einsum('ij,ijk->ik', g, mm)[:, free])
            X = T[..., :3, 3]
            groups = [('obs', X[:, :, :, None, :] - self.c['centers'][None, :, None, :],
                       self.c['radii'][None, None, None, :] + 3.5 + .54 + self.om)]
            if self.self_term:
                i, j = self.pairs
                groups.append(('self', X[:, :, i] - X[:, :, j], 7. + 3.8 + self.sm))
            for kind, rel, need in groups:
                if self.swept:
                    vel = np.diff(rel, axis=1)
                    f = np.clip(-np.sum(rel[:, :-1]*vel, -1)/np.maximum(np.sum(vel**2, -1), 1e-24), 0, 1)
                    line = rel[:, :-1] + f[..., None]*vel
                else:
                    f = np.zeros(rel.shape[:-1])[:, :-1]
                    line = rel[:, 1:]
                    f = f + 1.
                dist = np.linalg.norm(line, axis=-1)
                gap = dist - (need if np.ndim(need) == 0 else np.broadcast_to(need, dist.shape))
                ix = np.where(gap < 0)
                if not len(ix[0]): continue
                r.append(w*gap[ix])
                if jac:
                    nrm = line[ix]/np.maximum(dist[ix][:, None], 1e-12)
                    s_, k_ = ix[0], ix[1]
                    rows = np.zeros((len(s_), n*8))
                    for tt, wt in ((k_, 1-f[ix]), (k_+1, f[ix])):
                        if kind == 'obs':
                            dd = d[s_, tt, ix[2], :3, 3]                      # (m,3,8)
                        else:
                            i_, j_ = self.pairs[0][ix[2]], self.pairs[1][ix[2]]
                            dd = d[s_, tt, i_, :3, 3] - d[s_, tt, j_, :3, 3]
                        gq = np.einsum('mi,mik->mk', nrm, dd)
                        rows += wt[:, None]*np.einsum('mk,mkb->mb', gq, Mk[s_, tt])
                    J.append(w*rows[:, free])
        r = np.concatenate(r)
        if jac:
            return r, np.vstack(J)
        return r @ r

    def lm(self, x, schedule):
        x = x.copy()
        for w, steps in schedule:
            mu = 3.
            for _ in range(steps):
                r, J = self.residual(x, w, True)
                f0 = r @ r
                H = J.T @ J
                g = J.T @ r
                dx = solve(H + mu*np.eye(len(H)), -g, assume_a='pos')
                if np.max(abs(dx)) < 1e-7: break
                for alpha in (1., .5, .25, .1):
                    y = x.copy()
                    y[1:-1] += alpha*dx.reshape(self.n-2, 4, 2)
                    if self.residual(y, w, False) < f0:
                        x = y
                        mu = max(1e-3, mu*.4)
                        break
                else:
                    mu *= 10
                    if mu > 1e6: break
        return x

    # ---------------------------------------------------------- continuation
    def knot_ik(self, xprev, xk, k, iters=12):
        """Solve knot k only (all scenarios) with knot clearance hinges."""
        c, S = self.c, len(self.scen)
        lag = c['lag'][self.scen, k][..., None]
        G = c['gain'][self.scen, k]
        b = c['bias'][self.scen, k]
        dest = self.dest[k]
        cen = c['centers'][k]
        need = c['radii'] + 3.5 + .54 + self.om
        def evalr(z, jac):
            mix = (1-lag)*z + lag*xprev
            q = np.einsum('sjab,sjb->sja', G, mix) + b
            T = Robot.forward_kinematics(q)
            r = [((T[:, -1, :3, :] - dest)*self.scale).ravel(), .15*(z - xprev).ravel()*np.sqrt(len(self.scen))]
            X = T[:, :, :3, 3]
            rel = X[:, :, None] - cen
            dist = np.linalg.norm(rel, axis=-1)
            gap = dist - need
            ix = np.where(gap < 0)
            r.append(60*gap[ix])
            if self.self_term:
                i, j = self.pairs
                rs = X[:, i] - X[:, j]
                ds = np.linalg.norm(rs, axis=-1)
                gs = ds - 7 - 3.8 - self.sm
                iy = np.where(gs < 0)
                r.append(60*gs[iy])
            sz = np.linalg.norm(q, axis=-1)
            r.append(30*np.maximum(sz - 1.74, 0).ravel())
            r.append(30*np.maximum(np.linalg.norm(z, axis=-1) - 1.74, 0))
            r = np.concatenate(r)
            if not jac: return r @ r
            eps = 1e-6
            dq = np.einsum('sjab,s->sjab', G, np.ones(S))  # dq/dz per section: G*(1-lag)
            Jz = []
            pert = Robot.forward_kinematics(q[None] + eps*np.eye(8).reshape(8, 1, 4, 2))
            d = np.moveaxis((pert - T)/eps, 0, -1)       # (S,37,4,4,8)
            B = np.zeros((S, 8, 8))
            for jj in range(4):
                B[:, 2*jj:2*jj+2, 2*jj:2*jj+2] = (1-lag[:, jj, :, None])*G[:, jj]
            tip = (d[:, -1, :3]*self.scale[:, None]).reshape(S, 12, 8)
            Jz.append(np.einsum('sib,sbz->siz', tip, B).reshape(-1, 8))
            Jz.append(.15*np.sqrt(len(self.scen))*np.tile(np.eye(8), (S, 1)))
            if len(ix[0]):
                nrm = rel[ix]/dist[ix][:, None]
                gq = np.einsum('mi,mik->mk', nrm, d[ix[0], ix[1], :3, 3])
                Jz.append(60*np.einsum('mk,mkz->mz', gq, B[ix[0]]))
            if self.self_term and len(iy[0]):
                i, j = self.pairs[0][iy[1]], self.pairs[1][iy[1]]
                nrm = rs[iy]/ds[iy][:, None]
                gq = np.einsum('mi,mik->mk', nrm, d[iy[0], i, :3, 3] - d[iy[0], j, :3, 3])
                Jz.append(60*np.einsum('mk,mkz->mz', gq, B[iy[0]]))
            m = np.maximum(sz - 1.74, 0) > 0
            rowsq = np.zeros((S, 4, 8))
            for jj in range(4):
                rowsq[:, jj] = np.einsum('sa,sab->sb', q[:, jj]/np.maximum(sz[:, jj, None], 1e-12),
                                        np.pad(B[:, 2*jj:2*jj+2], ((0, 0), (0, 0), (0, 0))))
            Jz.append(30*(rowsq*m[..., None]).reshape(-1, 8))
            zn = np.linalg.norm(z, axis=-1)
            mz = zn > 1.74
            rz = np.zeros((4, 8))
            for jj in range(4):
                if mz[jj]: rz[jj, 2*jj:2*jj+2] = z[jj]/zn[jj]
            Jz.append(30*rz)
            return r, np.vstack(Jz)
        z = xk.copy()
        mu = 1e-2
        for _ in range(iters):
            r, J = evalr(z, True)
            f0 = r @ r
            dz = solve(J.T @ J + mu*np.eye(8), -J.T @ r, assume_a='pos').reshape(4, 2)
            for al in (1., .5, .25):
                if evalr(z + al*dz, False) < f0:
                    z = z + al*dz
                    mu = max(1e-4, mu*.3)
                    break
            else:
                mu *= 10
        return z

    def continuation(self, forward=True):
        n = self.n
        x = np.zeros((n, 4, 2))
        x[0], x[-1] = self.c['start'], self.c['goal']
        ramp = np.linspace(self.c['start'], self.c['goal'], n)
        if forward:
            for k in range(1, n-1):
                guess = x[k-1] + (x[k-1] - x[k-2] if k > 1 else 0)*.8
                x[k] = self.knot_ik(x[k-1], guess, k)
        else:
            x[-2] = x[-1]
            for k in range(n-2, 0, -1):
                guess = x[k+1] + (x[k+1] - x[k+2] if k < n-2 else 0)*.8
                x[k] = self.knot_ik(x[k+1] if k < n-1 else x[k+1], guess, k)
        return x

    def evaluate(self, x):
        """Return (violation, normalised pooled score) using all three scenarios."""
        c = self.c
        q = (np.einsum('sab,b->sa', self._Mall, x.ravel()) + c['bias'].reshape(3, -1)).reshape(3, self.n, 4, 2)
        T = Robot.forward_kinematics(q)
        X = T[..., :3, 3]
        P = np.linalg.norm(X[:, :, -1] - c['position'], axis=-1)
        E = np.swapaxes(c['rotation'], -1, -2) @ T[:, :, -1, :3, :3]
        R = np.degrees(np.arccos(np.clip((np.trace(E, axis1=-2, axis2=-1)-1)/2, -1, 1)))
        Lz = Robot.calculate_tendon_lengths(x)
        V = np.diff(Lz, axis=0)/DT; A = np.diff(V, axis=0)/DT; Jk = np.diff(A, axis=0)/DT
        rel = X[:, :, :, None] - c['centers'][None, :, None]
        vel = np.diff(rel, axis=1)
        f = np.clip(-np.sum(rel[:, :-1]*vel, -1)/np.maximum(np.sum(vel**2, -1), 1e-24), 0, 1)
        obs = (np.linalg.norm(rel[:, :-1] + f[..., None]*vel, axis=-1) - c['radii'] - 3.5).min()
        i, j = self.pairs
        rel = X[:, :, i] - X[:, :, j]
        vel = np.diff(rel, axis=1)
        f = np.clip(-np.sum(rel[:, :-1]*vel, -1)/np.maximum(np.sum(vel**2, -1), 1e-24), 0, 1)
        slf = (np.linalg.norm(rel[:, :-1] + f[..., None]*vel, axis=-1) - 7).min()
        viol = max(0, .54 - obs) + max(0, 3.8 - slf) + max(0, P.max()-1.96) + max(0, R.max()-1.59) \
            + max(0, abs(V).max()-3.83) + max(0, abs(A).max()-13.95) \
            + max(0, np.linalg.norm(x, axis=-1).max()-1.78) + max(0, np.linalg.norm(q, axis=-1).max()-1.78)
        sc = max(np.mean(P**4)**.25/1.12, np.mean(R**4)**.25/.88, np.sqrt(np.mean(V**2))/1.42,
                 np.sqrt(np.mean(A**2))/4.84, np.sqrt(np.mean(Jk**2))/25.3)
        return viol, sc

    def solve(self):
        sched = [(0, 15), (3, 12), (20, 12), (120, 15)]
        if self.mode == 'ramp':
            return self.lm(np.linspace(self.c['start'], self.c['goal'], self.n), sched)
        full = Planner(self.c, 'ramp')
        self._Mall = full.M
        cands = []
        for fwd in (True, False):
            x0 = self.continuation(fwd)
            cands.append(self.lm(x0, [(30, 10), (120, 20), (400, 10)]))
        cands.append(self.lm(np.linspace(self.c['start'], self.c['goal'], self.n), sched))
        best = min(cands, key=lambda z: self.evaluate(z))
        return best


class TrajOptimizer:
    MODE = 'ramp'
    KW = {}

    def __init__(self, case):
        self.case = case

    def optimize_tip_traj_follow(self):
        x = Planner(self.case, self.MODE, **self.KW).solve()
        x[0], x[-1] = self.case['start'], self.case['goal']
        return np.ascontiguousarray(x, dtype=np.float64)
