import itertools
import numpy as np

def convert_state(state, haplotype, all_states):
    if haplotype in ["B", "D", "hap2", "hap4"]:
        common_state = set(all_states) ^ set(state)
    else:
        common_state = state
    return common_state


def create_transition_matrix(states, stay_same_likelihood, change_punishment):
    num_states = len(states)
    transition_matrix = np.zeros([num_states, num_states])

    for i in range(num_states):
        for j in range(num_states):

            dissimilarity = len(set(states[i]) ^ set(states[j]))

            if dissimilarity == 0:
                likelihood = stay_same_likelihood
            else:
                likelihood = (stay_same_likelihood - change_punishment) ** dissimilarity

            transition_matrix[i][j] = likelihood

    return transition_matrix


def powerset(iterable):
    "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    s = list(iterable)
    return itertools.chain.from_iterable(
        itertools.combinations(s, r) for r in range(len(s) + 1)
    )


def marker_table(raw):
    """Encode sibling subsets and canonical A or C carriage."""
    T, N, _ = raw.alt.shape
    children = tuple(range(N))
    states = list(powerset(children))
    bits = np.array([[int(c in s) for c in children] for s in states])
    changes = -np.log2(create_transition_matrix(states, 1., .5)).astype(int)
    calls = raw.alt.copy()
    for t in range(T):
        for side in range(2):
            phase = "ABCD"[2*side + raw.phase[t, side]]
            present = np.flatnonzero(raw.alt[t,:,side] == 1)
            first = convert_state(present, phase, children)
            for c in children:
                if calls[t,c,side] >= 0:
                    calls[t,c,side] = int(c in first)
    return bits, changes, calls


# EDIT BELOW
STEPP = np.array([.06, .14, .30, .30, .14, .06])


def _lg(x):
    return np.log(np.maximum(x, 1e-300))


def _side(panel, s):
    """Joint per-side HMM over (assembly reversal F, child backbones H, focus tract state).

    Tract state per side: 0 not started, 1 onset row (forced continuation), 2 active, 3 ended.
    Each side models its own tract independently (onset start*side prior); bridges/parity,
    offspring tags and repeat lengths are not used for inheritance."""
    T, N, _ = panel.marker.shape
    B = 2 ** (N + 1)
    K = 4 * B
    bs = np.arange(B)
    Fb = bs & 1
    Hb = (bs[:, None] >> (1 + np.arange(N))[None, :]) & 1
    Fk = np.repeat(Fb, 4)
    Hk = np.repeat(Hb, 4, axis=0)
    tau = np.tile(np.arange(4), B)
    intr = ((tau == 1) | (tau == 2)).astype(int)
    focus = panel.focus
    side_p = panel.paternal if s == 0 else 1 - panel.paternal
    pon = panel.start * side_p

    def dbits(t):
        D = Hk.copy()
        if focus[t] >= 0:
            D[:, focus[t]] ^= intr
        return D

    Ds = [dbits(t) for t in range(T)]
    logE = np.zeros((T, K))
    a = panel.anchor[:, s]
    mk = panel.marker[:, :, s]
    e = panel.error[:, :, s]
    for t in range(T):
        if a[t] >= 0:
            logE[t] += np.where(Fk == a[t], np.log(.955), np.log(.045))
        loc = Ds[t] ^ Fk[:, None]
        agree = (loc == 0) == (mk[t][None, :] == 1)
        ll = np.where(agree, _lg(1 - e[t])[None, :], _lg(e[t])[None, :])
        logE[t] += np.where(mk[t][None, :] >= 0, ll, 0).sum(-1)
        if focus[t] < 0:
            logE[t] += np.where(tau == 0, 0, -1e9)
    p0 = panel.flip[0, s]
    logpi = np.where(Fk == 1, _lg(p0), _lg(1 - p0))
    pt0 = np.array([1 - pon[0], pon[0], 0, 0]) if focus[0] >= 0 else np.array([1., 0, 0, 0])
    logpi = logpi + _lg(pt0)[tau]
    X = Hb[:, None, :] ^ Hb[None, :, :]
    dF = Fb[:, None] ^ Fb[None, :]
    Ms = [None]
    for t in range(1, T):
        sw, fl = panel.switch[t, s], panel.flip[t, s]
        lm = np.where(dF == 1, _lg(fl), _lg(1 - fl)) + np.where(X == 1, _lg(sw), _lg(1 - sw)).sum(-1)
        for j in range(N):
            c = panel.contrast[t, j, s]
            if c >= 0:
                k = panel.peer[t, j, s]
                lm = lm + np.where((X[..., j] ^ X[..., k]) == c, np.log(.976), np.log(.024))
        Mb = np.exp(lm - lm.max())
        Tt = np.zeros((4, 4))
        p = pon[t]
        if focus[t] < 0:
            Tt[:, 0] = 1
        elif focus[t - 1] != focus[t]:
            Tt[:, 0] = 1 - p; Tt[:, 1] = p
        else:
            x = panel.extend[t]
            Tt[0, 0] = 1 - p; Tt[0, 1] = p; Tt[1, 2] = 1; Tt[2, 2] = x; Tt[2, 3] = 1 - x; Tt[3, 3] = 1
        Ms.append(np.kron(Mb, Tt))
    E = np.exp(logE - logE.max(1, keepdims=True))
    al = np.zeros((T, K)); be = np.ones((T, K))
    x = np.exp(logpi - logpi.max()) * E[0]
    al[0] = x / x.sum()
    for t in range(1, T):
        x = (al[t - 1] @ Ms[t]) * E[t]
        al[t] = x / x.sum()
    for t in range(T - 2, -1, -1):
        x = Ms[t + 1] @ (E[t + 1] * be[t + 1])
        be[t] = x / x.sum()
    g = al * be
    g /= g.sum(1, keepdims=True)
    origin = np.zeros((T, N)); loc0 = np.zeros((T, N)); interval = np.zeros((T, N))
    for t in range(T):
        origin[t] = g[t] @ (Ds[t] == 0)
        loc0[t] = g[t] @ ((Ds[t] ^ Fk[:, None]) == 0)
    for t in range(1, T):
        xi = al[t - 1][:, None] * Ms[t] * (E[t] * be[t])[None, :]
        xi /= xi.sum()
        ch = Ds[t - 1][:, None, :] ^ Ds[t][None, :, :]
        interval[t] = np.einsum("ij,ijn->n", xi, ch)
    return origin, interval, loc0


def infer(panel, evidence):
    T, N, _ = panel.marker.shape
    origin = np.zeros((T, N, 2)); interval = np.zeros((T, N, 2)); loc0 = np.zeros((T, N, 2))
    for s in range(2):
        origin[..., s], interval[..., s], loc0[..., s] = _side(panel, s)
    origin = origin.clip(0, 1)
    lo = np.abs(np.diff(origin, axis=0)); hi = 1 - np.abs(origin[:-1] + origin[1:] - 1)
    interval[1:] = np.minimum(np.maximum(interval[1:], lo), hi)
    interval[0] = 0
    # listed-allele probabilities per side
    o = panel.orient[:, None, :]
    lst0 = o * loc0 + (1 - o) * (1 - loc0)                 # T,N,2
    pf = np.stack([lst0[..., 0], 1 - lst0[..., 0]], -1)
    pm = np.stack([lst0[..., 1], 1 - lst0[..., 1]], -1)
    pw = (pf[..., :, None] * pm[..., None, :]).reshape(T, N, 4)
    # class prior per pair (marginal clone, no sibling coupling)
    indep = np.zeros((T, 13))
    r, f = panel.risk[:, None], panel.father[:, None]
    indep[:, 1:7] = r * f * STEPP
    indep[:, 7:] = r * (1 - f) * STEPP
    indep[:, 0] = 1 - panel.risk
    cand = panel.candidate
    cs = (cand > 6).astype(int)
    prior = np.zeros((T, 4, 13))
    for p in range(4):
        idx = np.where(cs == 0, p // 2, p % 2)
        pt = panel.mosaic * np.where(idx == 0, panel.allele, 1 - panel.allele) * panel.fraction
        prior[:, p] = (1 - pt)[:, None] * indep
        prior[np.arange(T), p, cand] += pt
    post = (pw[..., None] * prior[:, None] * evidence["lik"]).sum(2)
    post /= post.sum(-1, keepdims=True)
    ev = post
    ev[~panel.valid] = 0
    ev[~panel.valid, 0] = 1
    ev = ev / ev.sum(-1, keepdims=True)
    return origin, interval, ev
