"""Independent protected reference operators for bme-205 verifier."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import csr_matrix

PROTECTED_PREFIXES = {
    "bolus_simulation.py": (
        4266,
        "cba9113cce43b0ae40ac1e9b28422e6ff2c0c62d7ebaecf490b4138510a8ae57",
    ),
    "inference.py": (
        1544,
        "c205fa1e6455d5c4a3949d107746c17dbdc14b6340e30fa1516b34cadc609600",
    ),
}


class GammaVariate:
    def __init__(self, t0=0.0, alpha=2.0, beta=1.0):
        self.t0 = t0
        self.alpha = alpha
        self.beta = beta

    def sample(self, t):
        t_eff = t - self.t0
        if t_eff < 0:
            return 0.0
        t_eff = max(t_eff, 1e-6)
        return (t_eff ** self.alpha) * np.exp(-t_eff / self.beta)


class VesselNode:
    def __init__(self, x=0.0, y=0.0, z=0.0, d=0.0, next=None):
        self.x = x
        self.y = y
        self.z = z
        self.d = d
        self.next = [] if next is None else next


def compute_contrast_dynamics(
    head,
    add_gamma=False,
    V_base=1.0,
    P_flow=1.0,
    alpha=2.0,
    beta=1.0,
    branch_velocity_jitter=0.0,
    dispersion_gain=0.0,
    rng=None,
):
    rng = np.random.default_rng() if rng is None else rng
    head.t0 = 0.0
    max_t0 = 0.0
    stack = [head]
    while stack:
        node = stack.pop()
        max_t0 = max(max_t0, node.t0)
        for child in node.next:
            segment_length = (
                (node.x - child.x) ** 2
                + (node.y - child.y) ** 2
                + (node.z - child.z) ** 2
            ) ** 0.5
            jitter = (
                float(np.exp(rng.normal(0.0, branch_velocity_jitter)))
                if branch_velocity_jitter > 0
                else 1.0
            )
            segment_velocity = V_base * (child.d ** P_flow) * jitter * child.factor
            time_to_traverse = (
                segment_length / segment_velocity
                if segment_velocity > 1e-6
                else float("inf")
            )
            child.t0 = node.t0 + time_to_traverse
            stack.append(child)

    if add_gamma:
        stack = [head]
        while stack:
            node = stack.pop()
            spread = 1.0 + dispersion_gain * (
                node.t0 / max_t0 if max_t0 > 0 else 0.0
            )
            node.gamma = GammaVariate(t0=node.t0, alpha=alpha, beta=beta * spread)
            stack.extend(node.next)

    return head, max_t0


def propagate(c, q):
    nodes = [VesselNode(*row) for row in c["tree"]]
    for j, (i, g) in enumerate(zip(c["parent"], c["group"]), 1):
        nodes[i].next.append(nodes[j])
        nodes[j].factor = q[g]
    start, beta, gain = q[-3:]
    alpha, speed, spread = c["cal"]
    compute_contrast_dynamics(
        nodes[0],
        True,
        speed,
        1.0,
        alpha,
        beta,
        dispersion_gain=spread,
        rng=np.random.default_rng(0),
    )
    norm = max(
        1.0e-6,
        max(n.gamma.sample(n.t0 + alpha * n.gamma.beta) for n in nodes),
    )
    density = np.array(
        [[n.gamma.sample(s - start) for n in nodes] for s in c["time"]]
    )
    return np.array([n.t0 + start for n in nodes]), density / norm


def _residual_from_pair(reconstruction, original, boost=0.5):
    diff = reconstruction.astype(float) - original.astype(float)
    return np.clip(diff / boost, 0, 255)


def response(c):
    h, w = c["ref"].shape
    return csr_matrix(
        (c["value"], (c["pixel"], c["node"])),
        shape=(h * w, len(c["tree"])),
    )


def fields(c):
    y, x = np.indices(c["ref"].shape, dtype=float)
    u = 2 * x / (x.shape[1] - 1) - 1
    v = 2 * y / (x.shape[0] - 1) - 1
    return np.array([y, x]), np.array(
        [
            np.ones_like(u),
            u,
            v,
            u * v,
            np.cos(np.pi * u) * np.cos(np.pi * v),
        ]
    )


def render(c, q, warp, shift):
    t0, curves = propagate(c, q)
    pos, basis = fields(c)
    proj = (response(c) @ curves.T).T.reshape(c["cine"].shape)
    bg, vessels = [], []
    for img, a, d in zip(proj, warp, shift):
        coords = pos + (a @ basis.reshape(5, -1)).reshape(pos.shape)
        bg.append(map_coordinates(c["ref"], coords, order=1, mode="nearest"))
        vessels.append(
            map_coordinates(
                img, pos - d[:, None, None], order=1, mode="grid-constant", cval=0.0
            )
        )
    bg = np.array(bg)
    residual = _residual_from_pair(bg, bg - q[-1] * np.array(vessels))
    return bg, residual, curves
