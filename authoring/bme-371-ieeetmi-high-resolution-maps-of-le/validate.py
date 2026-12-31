"""Private geometry checks, independent of the scored inference run."""

import numpy as np
import mechanics
from phantom import generate, mechanics as independent
from estimate import calculate_principal_strains_covariant as convert

# Shear, biaxial compression, rigid rotation and uniform expansion on an oblique face.
p = np.array([[1.0, 3.0, 2.0], [3.0, 5.0, 1.0], [0.0, 6.0, 4.0]])
f = np.array([[0, 1, 2]])
R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
y = np.array(
    [
        p @ R + 4,
        0.91 * p,
        1.2 * p,
        p @ np.array([[1.0, 0.18, 0.07], [0, 1.1, 0], [0, 0, 0.99]]),
    ]
)
S, P, _, _ = independent(p, f, y)
n = p[f]
e = mechanics.local_cartesian(n)[:, :2]
B = (n[:, 1:] - n[:, :1]) @ e.swapaxes(-1, -2)
G, g = mechanics.metric_tensor(n), mechanics.metric_tensor(y[:, f])
E = convert(G, g, B)
assert np.max(abs(S - e.swapaxes(-1, -2) @ E @ e)) < 1e-12
np.testing.assert_allclose(P[:3, 0], [0, (0.91**2 - 1) / 2, 0.22], atol=1e-8)
legacy = mechanics.solver.calculate_principal_strains_covariant(G, g, B)
print(
    "chart max error",
    np.max(abs(E - e @ S @ e.swapaxes(-1, -2))),
    "starter",
    np.max(abs(E - legacy)),
)
for seed in (371, 3305100845, 345125460, 3811775587):
    r = []
    for j in range(12):
        for i in range(20):
            c, t = generate(seed, j, i)
            x = c["points"] * c["spacing"]
            u = t - x
            f = c["faces"]
            assert len(f) == 2 * len(x) - 4
            a, b, d = x[f].transpose(1, 0, 2)
            assert np.all(((a - x.mean(0)) * np.cross(b - a, d - a)).sum(1) > 0)
            assert np.max(abs(u[0])) < 1e-10 and np.max(abs(u.mean(1))) < 1e-10
            _, _, A, J = independent(x, f, t)
            r.append((A.min(), J.min(), J.max(), np.linalg.norm(u, axis=2).max()))
    r = np.array(r)
    print(
        seed,
        "min face area, J bounds, max motion",
        r[:, 0].min(),
        r[:, 1].min(),
        r[:, 2].max(),
        r[:, 3].max(),
    )
