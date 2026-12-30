"""GPL-3.0. Adapted 2026-12-30 for calibrated branch factors and inverse fitting."""
import numpy as np

class GammaVariate:
    """
    Gamma-variate function for contrast concentration profile.
    I(t) = A * (t - t0)^alpha * exp(-(t - t0) / beta)
    A is implicitly handled by normalization later, here we just compute the shape.
    """

    def __init__(self, t0=0.0, alpha=2.0, beta=1.0):
        self.t0 = t0
        self.alpha = alpha
        self.beta = beta

    def sample(self, t):
        t_eff = t - self.t0
        # Only compute for t >= t0 (contrast arrives)
        if t_eff < 0:
            return 0.0
        # Use a small epsilon to prevent (t-t0)^alpha from becoming 0 when t=t0
        t_eff = max(t_eff, 1e-6)

        # Gamma-variate shape
        concentration = (t_eff ** self.alpha) * np.exp(-t_eff / self.beta)
        return concentration

class VesselNode:
    """The Class for a vessel node. d is the diameter."""

    def __init__(self, x=0.0, y=0.0, z=0.0, d=0.0, next=None):
        self.x = x
        self.y = y
        self.z = z
        self.d = d
        self.next = [] if next is None else next


def compute_contrast_dynamics(head, add_gamma=False, V_base=1.0, P_flow=1.0, alpha=2.0, beta=1.0,
                              branch_velocity_jitter=0.0, dispersion_gain=0.0, rng=None):
    """Assign arrival times and gamma-variate curves to every node of the tree.

    Arrival time: ``t0(child) = t0(parent) + L / v`` with the segment velocity
    ``v = V_base * d_child ** P_flow * j`` (Murray's-law-consistent flow, ``j`` a
    per-branch log-normal jitter, see below).

    Diversity controls (both default to 0 = the original behaviour):

    * ``branch_velocity_jitter``: standard deviation of ``log j``.  Each child
      segment draws its own factor, so sibling branches fill at different speeds
      and the tree is never filled perfectly symmetrically (as in real
      angiograms, where daughter branches of similar calibre opacify at
      different times).
    * ``dispersion_gain``: the bolus disperses along its path; the time constant
      of a node's gamma-variate is ``beta * (1 + dispersion_gain * t0 / max_t0)``
      so distal segments have a broader, lower and later-peaking enhancement
      curve than the trunk.  With 0 every node has the same curve shape.
    """
    rng = np.random.default_rng() if rng is None else rng

    # Pass 1: arrival times (depth-first).
    head.t0 = 0.0
    max_t0 = 0.0
    stack = [head]
    while stack:
        node = stack.pop()
        max_t0 = max(max_t0, node.t0)
        for child in node.next:
            segment_length = ((node.x - child.x) ** 2 + (node.y - child.y) ** 2 + (node.z - child.z) ** 2) ** 0.5
            jitter = float(np.exp(rng.normal(0.0, branch_velocity_jitter))) if branch_velocity_jitter > 0 else 1.0
            segment_velocity = V_base * (child.d ** P_flow) * jitter * child.factor
            time_to_traverse = segment_length / segment_velocity if segment_velocity > 1e-6 else float("inf")
            child.t0 = node.t0 + time_to_traverse
            stack.append(child)

    # Pass 2: enhancement curves (need max_t0 for the dispersion law).
    if add_gamma:
        stack = [head]
        while stack:
            node = stack.pop()
            spread = 1.0 + dispersion_gain * (node.t0 / max_t0 if max_t0 > 0 else 0.0)
            node.gamma = GammaVariate(t0=node.t0, alpha=alpha, beta=beta * spread)
            stack.extend(node.next)

    return head, max_t0


def propagate(c, q):
    """Arrival seconds and unitless concentration in node order."""
    nodes = [VesselNode(*row) for row in c['tree']]
    for j, (i, g) in enumerate(zip(c['parent'], c['group']), 1):
        nodes[i].next.append(nodes[j])
        nodes[j].factor = q[g]
    start, beta, gain = q[-3:]
    alpha, speed, spread = c['cal']
    compute_contrast_dynamics(nodes[0], True, speed, 1., alpha, beta,
                              dispersion_gain=spread, rng=np.random.default_rng(0))
    norm = max(1.e-6, max(n.gamma.sample(n.t0 + alpha * n.gamma.beta) for n in nodes))
    density = np.array([[n.gamma.sample(s - start) for n in nodes] for s in c['time']])
    return np.array([n.t0 + start for n in nodes]), density / norm


# === extension ===
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

def _fast_propagate(case, q):
    tree = case['tree']
    parent = case['parent']
    group = case['group']
    alpha, speed, spread = case['cal']
    start, beta, gain = q[-3], q[-2], q[-1]
    N = len(tree)
    t0 = np.zeros(N, dtype=np.float64)
    # parent[k] < k + 1 guaranteed by contract
    diff = tree[1:, :3] - tree[parent, :3]
    seg_len = np.sqrt(np.sum(diff * diff, axis=1))
    vel = speed * tree[1:, 3] * q[group]
    dt = np.where(vel > 1e-6, seg_len / vel, np.inf)
    for j in range(1, N):
        t0[j] = t0[parent[j - 1]] + dt[j - 1]
    max_t0 = float(np.max(t0))
    beta_n = beta * (1.0 + spread * (t0 / max_t0 if max_t0 > 0.0 else 0.0))
    # Continuous peak for each node is at t_eff = alpha * beta_n
    peak_t = np.maximum(alpha * beta_n, 1e-6)
    peaks = (peak_t ** alpha) * np.exp(-peak_t / beta_n)
    norm = max(1e-6, float(np.max(peaks)))

    t_eff = case['time'][:, None] - start - t0[None, :]
    pos = t_eff >= 0.0
    te = np.maximum(t_eff, 1e-6)
    vals = np.where(pos, (te ** alpha) * np.exp(-te / beta_n[None, :]), 0.0)
    return t0 + start, vals / norm

def fit(case, unshifted_deficit, q_init=None):
    G = int(np.max(case['group'])) + 1
    T, H, W = case['cine'].shape
    R = csr_matrix((case['value'], (case['pixel'], case['node'])), shape=(H * W, len(case['tree'])))
    active = np.asarray(R.sum(axis=1)).ravel() > 1e-4

    lb = np.full(G + 3, 0.4, dtype=np.float64)
    ub = np.full(G + 3, 2.0, dtype=np.float64)
    lb[-3:] = [-0.03, 0.055, 5.0]
    ub[-3:] = [0.23, 0.21, 16.0]

    q0 = np.ones(G + 3, dtype=np.float64)
    q0[-3:] = [0.05, 0.12, 10.5]

    if not np.any(active) or np.max(np.abs(unshifted_deficit)) < 1e-4:
        return q0

    R_sub = R[active]
    y_obs = unshifted_deficit.reshape(T, H * W)[:, active]
    sigma = max(float(case['sigma']), 1.0)
    delta = 2.5 * sigma

    def huber_obj(q):
        _, u = _fast_propagate(case, q)
        pred = q[-1] * (R_sub @ u.T).T
        err = pred - y_obs
        ae = np.abs(err)
        loss = np.where(ae <= delta, 0.5 * err * err, delta * (ae - 0.5 * delta))
        return float(np.mean(loss))

    if q_init is None:
        best_q = q0.copy()
        best_val = np.inf
        for st in (-0.01, 0.04, 0.10, 0.16):
            for bt in (0.08, 0.12, 0.17):
                qc = q0.copy()
                qc[-3] = st
                qc[-2] = bt
                _, u = _fast_propagate(case, qc)
                pred_u = (R_sub @ u.T).T
                num = float(np.sum(pred_u * y_obs))
                den = max(float(np.sum(pred_u * pred_u)), 1e-9)
                qc[-1] = float(np.clip(num / den, 5.0, 16.0))
                val = huber_obj(qc)
                if val < best_val:
                    best_val = val
                    best_q = qc
        q_start = best_q
    else:
        q_start = np.clip(np.asarray(q_init, dtype=np.float64), lb, ub)

    res = minimize(
        huber_obj,
        q_start,
        method='L-BFGS-B',
        bounds=list(zip(lb, ub)),
        options={'maxiter': 55, 'ftol': 1e-7},
    )
    return np.clip(res.x.astype(np.float64), lb, ub)
