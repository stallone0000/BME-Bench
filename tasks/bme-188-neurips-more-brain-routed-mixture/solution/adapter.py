"""Joint retinotopic reconstruction in the acquired temporal subspace."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse.linalg import LinearOperator, cg
from itertools import product
from threadpoolctl import threadpool_limits
from prf import create_prf_matrix


def spatial(p):
    kernels = []
    for gaze in p['gaze']:
        x, y = (p['xy'] + gaze).T
        a = create_prf_matrix(dict(angle=np.rad2deg(np.arctan2(y, x)),
                                   ecc=np.hypot(x, y), sigma=p['sigma']), 8, 3.5)
        kernels.append(a / a.sum(1)[:, None])
    return np.stack(kernels)


def subject_maps(p, tuning):
    return (spatial(p)[:, :, None, :] * tuning[None, :, :, None]).reshape(
        len(p['gaze']), len(tuning), -1)


def projector(p, r):
    # Marginalize absent frames before eliminating the nuisance subspace.
    idx, = np.where(r['keep'])
    b = p['rho'] ** np.diff(idx)
    q = np.eye(len(idx)) - np.diag(b, -1)
    q[1:] /= np.sqrt(1 - b*b)[:, None]
    z = q @ r['z'][idx]
    q -= z @ (np.linalg.pinv(z) @ q)
    return q


def faults(p, r, q):
    # Detect intermittent slice artifacts with the temporal prediction
    # residual. Remove smooth common physiology before pooling by slab.
    h = r['h'][:, r['keep']]
    y = r['y'][r['keep']]
    if y.shape[1] < 24:
        return np.zeros_like(y, dtype=bool)
    yy = y / p['noise']
    est = np.zeros_like(yy)
    proj = precision(p, slice(None))
    # Conservative temporal filter. Refit after removing impulse estimates.
    k = np.mean(h @ h.transpose(0, 2, 1), 0)
    f = q.T @ np.linalg.solve(np.eye(len(q)) + 12*q @ k @ q.T, q)
    diag = np.maximum(np.diag(f)[:, None], .01)
    for _ in range(7):
        z = est + .58 * proj(f @ (yy-est)) / diag
        strength = np.mean((z*p['noise']).reshape(len(y), -1, 24)**2, -1)**.5
        est = z * np.repeat(np.maximum(0, 1 - .26/(strength + 1e-9)), 24, 1)
    return np.repeat(strength > .65, 24, 1)


class Missing:
    # Extra coordinates in the normal system for contaminated raw samples.
    def __init__(self, p, r, order, q, mask):
        mask = mask[:, order]
        self.rows, self.cols = np.where(mask)
        self.scale = p['noise'][order][self.cols]**2 / 1.55**2
        self.q = q
        self.count = len(self.rows)
        self.diag = (q*q).sum(0)[self.rows] + self.scale
        self.y = (q @ r['y'][r['keep']])[:, order] / p['noise'][order]

    def forward(self, z):
        arr = np.zeros_like(self.y)
        arr[self.rows, self.cols] = z
        return self.q @ arr

    def back(self, a):
        return (self.q.T @ a)[self.rows, self.cols]



def precision(p, order):
    a = (p['modes'] / p['noise'][:, None])[order]
    l = cholesky(np.eye(a.shape[1]) + a.T @ a, lower=True)
    b = solve_triangular(l, a.T, lower=True)
    return lambda x: x - (x @ b.T) @ b


def invert(normal, rhs, precond, tol, steps):
    size = (rhs.size,)*2
    def lift(f):
        return LinearOperator(size, matvec=lambda v: f(v.reshape(rhs.shape)).ravel(), dtype=float)
    x, code = cg(lift(normal), rhs.ravel(), M=lift(precond), rtol=tol, maxiter=steps)
    if code < 0:
        raise ArithmeticError(code)
    return x.reshape(rhs.shape)


def sessions(p):
    order = np.argsort(p['group'])
    runs = []
    for r in p['runs']:
        q = projector(p, r)
        mask = faults(p, r, q)
        y = r['y'][r['keep']].copy()
        t, = np.where(r['keep'])
        for j in range(y.shape[1]):
            ok = ~mask[:, j]
            y[~ok, j] = np.interp(t[~ok], t[ok], y[ok, j])
        runs.append((r, q @ r['h'][:, r['keep']], ((q @ y) / p['noise'])[:, order],
                     Missing(p, r, order, q, mask)))
    return order, runs


def align(p, maps, runs):
    # Estimate an anchor using the tracked repetition only. Candidate
    # origins change both the immediate drive and all later gains.
    offsets = np.zeros((len(runs), len(np.unique(runs[0].raw['epoch']))), dtype=np.int64)
    if len(runs) == 1:
        return offsets
    anchor = Fields(p, maps, runs[:1], offsets[:1])
    ref = fit(anchor, runs[:1], [12, 12, 14])
    for i, a in enumerate(runs[1:], 1):
        r = a.raw
        table = []
        for opt in r['options']:
            keys = opt[r['look']]
            drive = np.empty((len(keys), len(a.invstd)))
            for key in np.unique(keys):
                idx = keys == key
                drive[idx] = ref[r['slot'][idx]] @ maps[key].T
            table.append(drive)
        table = np.stack(table)
        def score(option):
            b = table[np.array(option)[r['epoch']], np.arange(len(r['slot']))]
            v = a.observe(a.linearize(b,False)[0])-a.m.y
            u = a.prec(v)
            cost = np.sum(u*v)
            # Approximate reduction in loss profiling the bad coordinates.
            return cost - np.sum(a.m.back(u)**2 / a.m.diag)
        offsets[i] = min(product(range(len(table)), repeat=offsets.shape[1]), key=score)
    return offsets


class Run:
    """Work in vascular order, retaining the scanner and drainage permutations."""
    def __init__(self, p, order, r, h, y, missing):
        self.raw = r
        self.prec = precision(p, order)
        self.m = missing
        self.h = h
        self.group = [slice(i, i+n) for n, i in zip(np.bincount(p['group']),
                      np.r_[0, np.cumsum(np.bincount(p['group']))])]
        self.invstd = 1/p['noise'][order]
        self.strength = r['strength'][order]
        self.tonic = r['tonic'][order]
        self.base = r['base'][order]
        self.divert = r['divert'][order]
        natural = np.argsort(order)
        self.drain = natural[r['drain'][order]]
        self.source = np.argsort(self.drain)
        self.alias = natural[r['alias'][:, order]]
        self.breaks = r['segment'][r['keep']]
        self.leak = r['leak'][r['keep']]
        self.early = np.ascontiguousarray(r['h'][:,r['keep']])
        self.late = np.ascontiguousarray(r['delayed'][:,r['keep']])
        n = h.shape[2]
        self.history = np.zeros((n, n))
        for e, a in enumerate(r['retain']):
            self.history[e+1] = a*self.history[e]
            self.history[e+1, e] = 1-a
        slow = np.zeros((n+1, n+1))
        slow[0,0] = 1
        for e, a in enumerate(r['wash']):
            slow[e+1] = a*slow[e]
            slow[e+1, e+1] = 1-a
        slow[-1] *= r['rest']
        self.wash = slow[:-1, 1:].copy()
        self.start = slow[:-1, :1].copy()
        self.end = slow[-1,1:]
        self.rest = slow[-1,0]

        # Local normalized cross-correlation separates possible phase shifts.
        mask = np.ones_like(y)
        mask[self.m.rows, self.m.cols] = 0
        v = self.prec(y) / self.invstd
        stats = []
        for partner in self.alias:
            good = mask*mask[:, partner]
            ab = (good*v*v[:, partner]).sum(1)
            aa = (good*v*v).sum(1)
            stats.append(np.bincount(self.breaks, weights=ab) /
                         (np.bincount(self.breaks, weights=aa)+1e-10))
        corr = np.stack(stats)
        self.phase = corr.argmax(0)
        self.label = (corr.max(0) > .65).astype(int) ^ int(self.leak[0,0] > self.leak[0,1])
        self.set_mix()

    def set_mix(self):
        n, v = self.m.y.shape
        self.f = self.leak[np.arange(n), self.label[self.breaks], None]
        self.idx = self.alias[self.phase[self.breaks]] + np.arange(n)[:, None]*v

    def mix(self, y):
        return y + self.f*(y.ravel()[self.idx]-y)

    def project(self, parts):
        a, b = parts
        y, z = np.empty_like(self.m.y), np.empty_like(self.m.y)
        for g, s in enumerate(self.group):
            y[:,s] = self.early[g] @ a[:,s]
            z[:,s] = self.late[g] @ b[:,s]
        return y + z[:,self.source]

    def observe(self, parts, impulse=None):
        raw = self.mix(self.project(parts))*self.invstd
        if impulse is not None:
            raw[self.m.rows, self.m.cols] += impulse
        return self.m.q @ raw

    def register(self, parts, impulse):
        # Evaluate single-segment replacements in the projected GLS loss.
        # The common-mode precision acts across the entire readout.
        y = self.project(parts)
        current = self.mix(y)
        q = self.m.q
        target = self.m.y - self.m.forward(impulse) - (q @ current)*self.invstd
        grad = q.T @ self.prec(target)
        for j in range(len(self.phase)):
            rows = np.flatnonzero(self.breaks == j)
            if not len(rows):
                continue
            t = slice(rows[0],rows[-1]+1)
            block = y[t]
            alt = block[:,self.alias].transpose(1,0,2)-block
            changes = (block-current[t]+self.leak[t].T[None,:,:,None]*alt[:,None])*self.invstd
            changes = changes.reshape(-1,*block.shape)
            qj = q[:,t]
            reduced = (qj.T @ qj) @ changes
            score = np.sum(changes*(self.prec(reduced)-2*grad[t]),axis=(1,2))
            self.phase[j], self.label[j] = divmod(int(np.argmin(score)),2)
        self.set_mix()

    def pools(self, energy, carry):
        slow = self.wash @ energy + self.start*carry
        out = self.end @ energy + self.rest*carry
        return slow, out

    def linearize(self, b, initial, carry=0.):
        sq = b*b
        energy = np.full_like(b,.30) if initial else sq/(.64+sq)
        fast = self.history @ energy
        slow, out = self.pools(energy,carry)
        gain = 1/(1+self.strength*fast+self.tonic*slow)
        frac = self.base + self.divert*(.6*energy+.4*slow)
        amp = gain*b
        self.gain = gain
        self.left = -amp*gain
        self.right = 1.28*b/(.64+sq)**2
        self.frac = frac
        self.route = amp*self.divert
        return (amp*(1-frac), amp*frac), out

    def apply(self, b, carry, impulse=None):
        energy = self.right*b
        slow, out = self.pools(energy, carry)
        amp = self.gain*b + self.left*(self.strength*(self.history @ energy)+self.tonic*slow)
        late = self.frac*amp+self.route*(.6*energy+.4*slow)
        return self.observe((amp-late, late), impulse), out

    def adjoint(self, raw, tail):
        v = self.mix(raw*self.invstd)
        w = v[:,self.drain]
        a, b = np.empty_like(self.gain), np.empty_like(self.gain)
        for g, s in enumerate(self.group):
            a[:,s] = self.early[g].T @ v[:,s]
            b[:,s] = self.late[g].T @ w[:,s]
        delta = b-a
        amp = a+self.frac*delta
        transit = self.route*delta
        drive = self.left*amp
        slow = drive*self.tonic+.4*transit
        energy = (.6*transit + self.history.T @ (drive*self.strength)
                  + self.wash.T @ slow + self.end[:,None]*tail)
        return self.gain*amp+self.right*energy, self.start.T @ slow + self.rest*tail

    def power(self):
        fraction = self.frac.mean()
        mixing = np.mean(self.f**2+(1-self.f)**2)
        return ((self.h**2).sum(1) * np.mean(self.gain**2,axis=1)
                * ((1-fraction)**2+fraction**2)*mixing)


class Localizer:
    def __init__(self, p, order):
        r = p['runs'][0]
        k = spatial(p)[r['options'][0, r['look']]]
        local = p['known'][r['slot']].reshape(len(k), 2, 64)
        self.ev = np.einsum('evp,ecp->evc', k, local)[:, order]
        self.prior = 2.
        self.shape = (len(order), 2)

    def forward(self, i, x):
        return np.einsum('evc,vc->ev', self.ev, x)

    def back(self, i, v):
        return np.einsum('evc,ev->vc', self.ev, v)

    def preconditioner(self, runs):
        a, = runs
        b = np.empty_like(a.gain)
        for s, row in zip(a.group, a.power()):
            b[:, s] = row[:, None]
        gram = np.einsum('eva,evb->vab', self.ev, self.ev*b[:, :, None])
        inv = np.linalg.inv(gram*a.invstd[:, None, None]**2 + 2*np.eye(2))
        return lambda x: np.einsum('vab,vb->va', inv, x)

    def penalty(self, x):
        return self.prior*x


class Fields:
    def __init__(self, p, maps, runs, offsets):
        self.shape = (len(runs[0].raw['slot']), 128)
        self.prior = np.linalg.inv(p['cov'])
        self.bundle = []
        grams = {}
        for a, bias in zip(runs, offsets):
            r = a.raw
            keys = r['options'][bias[r['epoch']], r['look']]
            blocks = []
            for key in np.unique(keys):
                idx, = np.where(keys == key)
                m = maps[key]
                if key not in grams:
                    w = m*a.invstd[:, None]
                    grams[key] = np.stack([w[s].T @ w[s] for s in a.group]).reshape(len(a.h), -1)
                blocks.append((idx, r['slot'][idx], m, grams[key]))
            self.bundle.append(blocks)

    def forward(self, i, x):
        out = np.empty((len(x), self.bundle[i][0][2].shape[0]))
        for e, j, m, _ in self.bundle[i]:
            out[e] = x[j] @ m.T
        return out

    def back(self, i, v):
        out = np.empty(self.shape)
        for e, j, m, _ in self.bundle[i]:
            out[j] = v[e] @ m
        return out

    def penalty(self, x):
        return x @ self.prior

    def preconditioner(self, runs):
        blocks = np.tile(self.prior, (self.shape[0], 1, 1))
        for a, entries in zip(runs, self.bundle):
            power = a.power()
            for e, j, _, gram in entries:
                blocks[j] += (power[:, e].T @ gram).reshape(len(e), 128, 128)
        inv = np.linalg.inv(blocks)
        return lambda x: np.einsum('nij,nj->ni', inv, x)


def fit(design, runs, steps, seed=None):
    # Joint Gauss-Newton updates for tuning or repeated fields together
    # with raw readout impulses. Update discrete labels between steps.
    n = int(np.prod(design.shape))
    ends = np.cumsum([n]+[a.m.count for a in runs])
    def split(v):
        return v[:n].reshape(design.shape), [v[j:k] for j,k in zip(ends, ends[1:])]

    def normal(v=None):
        rhs = v is None
        x, z = split(current if rhs else v)
        terms, errors, carry = [], [], 0.
        grad = design.penalty(x)
        for i, a in enumerate(runs):
            if rhs:
                signal = a.observe(response[i], z[i]) - a.m.y
            else:
                signal, carry = a.apply(design.forward(i, x), carry, z[i])
            resid = a.m.q.T @ a.prec(signal)
            terms.append(resid[a.m.rows, a.m.cols] + a.m.scale*z[i])
            errors.append(resid)
        tail = 0.
        for i in reversed(range(len(runs))):
            adj, tail = runs[i].adjoint(errors[i], tail)
            grad += design.back(i, adj)
        return np.concatenate([grad.ravel()]+terms)

    def precond(v):
        x, z = split(v)
        return np.concatenate([pre(x).ravel()]+[u/a.m.diag for a,u in zip(runs,z)])

    current = np.zeros(ends[-1])
    if seed is not None:
        current[:n] = seed.ravel()
    for j, count in enumerate(steps):
        x, z = split(current)
        response, carry = [], 0.
        for i, a in enumerate(runs):
            b, carry = a.linearize(design.forward(i, x), j == 0 and seed is None, carry)
            if j:
                a.register(b, z[i])
            response.append(b)
        pre = design.preconditioner(runs)
        current -= invert(normal, normal(), precond, 2e-5, count)
    return split(current)[0]


def refine_faults(p, order, a, b):
    # The initial impulse detector assumes smooth response tails. Motion
    # at segment boundaries can instead introduce abrupt signal changes.
    # Test in scanner coordinates after subtracting the fitted tissue model.
    y = a.m.y - a.observe(b)
    q = a.m.q
    diag = np.maximum((q*q).sum(0), .01)
    guess = np.zeros_like(y)
    natural = np.argsort(order)
    for _ in range(16):
        z = guess + .55*(q.T @ a.prec(y-q @ guess))/diag[:,None]
        raw = (z/a.invstd)[:, natural].reshape(len(y), -1, 24)
        rms = np.sqrt(np.mean(raw*raw, axis=2))
        gain = np.maximum(0, 1-.12/(rms+1e-9))
        guess = z*np.repeat(gain, 24, axis=1)[:, order]
    mask = np.repeat(rms > .45, 24, axis=1)
    a.m = Missing(p, a.raw, order, q, mask)


@threadpool_limits.wrap(limits=1, user_api='blas')
def calibrate(p):
    order, data = sessions(p)
    runs = [Run(p, order, *r) for r in data]
    loc = Localizer(p, order)
    w = fit(loc, runs, [10, 12, 13, 14])
    if len(order) >= 24:
        b, _ = runs[0].linearize(loc.forward(0, w), False)
        refine_faults(p, order, runs[0], b)
        w = fit(loc, runs, [12, 15, 18], seed=w)
    return w[np.argsort(order)]


@threadpool_limits.wrap(limits=1, user_api='blas')
def recover(p, maps):
    order, data = sessions(p)
    raw = maps[:, order, :].copy()
    runs = [Run(p, order, *r) for r in data]
    offsets = align(p, raw, runs)
    design = Fields(p, raw, runs, offsets)
    x = fit(design, runs, [14, 16, 20])
    if len(order) >= 24:
        carry = 0.
        for i, run in enumerate(runs):
            b, carry = run.linearize(design.forward(i, x), False, carry)
            refine_faults(p, order, run, b)
        x = fit(design, runs, [20, 24, 28], seed=x)
    return offsets, x
