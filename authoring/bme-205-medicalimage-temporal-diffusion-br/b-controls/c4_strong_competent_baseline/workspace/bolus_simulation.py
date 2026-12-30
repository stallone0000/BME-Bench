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

from scipy.optimize import least_squares
from scipy.sparse import csr_matrix

def _fast_propagate(tree, parent, group, cal, times, q):
    N = len(tree)
    alpha, speed, spread = float(cal[0]), float(cal[1]), float(cal[2])
    start, beta, gain = float(q[-3]), float(q[-2]), float(q[-1])
    t0 = np.zeros(N, dtype=np.float64)
    for j in range(1, N):
        p = int(parent[j - 1])
        g = int(group[j - 1])
        dx = tree[j, 0] - tree[p, 0]
        dy = tree[j, 1] - tree[p, 1]
        dz = tree[j, 2] - tree[p, 2]
        seg_len = (dx * dx + dy * dy + dz * dz) ** 0.5
        vel = speed * tree[j, 3] * q[g]
        t0[j] = t0[p] + seg_len / max(vel, 1e-6)
    max_t0 = float(t0.max())
    beta_n = beta * (1.0 + spread * (t0 / max_t0 if max_t0 > 0 else 0.0))
    # Peak normalization over continuous time
    pk_t = np.maximum(alpha * beta_n, 1e-6)
    peaks = (pk_t ** alpha) * np.exp(-pk_t / beta_n)
    norm = max(1e-6, float(peaks.max()))
    dt = times[:, None] - start - t0[None, :]
    active = dt >= 0.0
    dt_eff = np.maximum(dt, 1e-6)
    U = np.where(active, (dt_eff ** alpha) * np.exp(-dt_eff / beta_n[None, :]), 0.0) / norm
    return t0 + start, U

def fit(case, vessel_obs_unshifted):
    """Fit full 18-parameter branch-resolved nonlinear transport model."""
    T, H, W = case["cine"].shape
    G = int(case["group"].max()) + 1
    tree = case["tree"]
    parent = case["parent"]
    group = case["group"]
    cal = case["cal"]
    times = case["time"]
    R = csr_matrix((case["value"], (case["pixel"], case["node"])), shape=(H * W, len(tree)))

    # Restrict residual evaluation to active vessel support pixels for speed
    support = np.asarray(R.sum(axis=1)).ravel() > 1e-4
    if not np.any(support):
        q = np.ones(G + 3, dtype=np.float64)
        q[-3:] = [0.05, 0.11, 10.0]
        return q
    R_sub = R[support]
    y_sub = vessel_obs_unshifted.reshape(T, H * W)[:, support]  # (T, K)

    # Stage 1: fit global (start, beta, gain) with q[:G] = 1
    lb3 = np.array([-0.03, 0.055, 5.0])
    ub3 = np.array([0.23, 0.21, 16.0])
    x0_3 = np.array([0.04, 0.11, 11.0])

    def res_global(p3):
        q = np.ones(G + 3, dtype=np.float64)
        q[-3:] = p3
        _, U = _fast_propagate(tree, parent, group, cal, times, q)
        pred = q[-1] * (R_sub @ U.T).T
        return (pred - y_sub).ravel()

    r1 = least_squares(res_global, x0_3, bounds=(lb3, ub3), loss="soft_l1", f_scale=4.0, max_nfev=35)

    # Stage 2: fit all G+3 parameters jointly
    lb = np.concatenate([np.full(G, 0.4), lb3])
    ub = np.concatenate([np.full(G, 2.0), ub3])
    x0 = np.concatenate([np.ones(G), np.clip(r1.x, lb3 + 1e-5, ub3 - 1e-5)])

    def res_full(q):
        _, U = _fast_propagate(tree, parent, group, cal, times, q)
        pred = q[-1] * (R_sub @ U.T).T
        return (pred - y_sub).ravel()

    r2 = least_squares(res_full, x0, bounds=(lb, ub), loss="soft_l1", f_scale=3.5, max_nfev=65)
    return np.clip(r2.x, lb, ub).astype(np.float64)
