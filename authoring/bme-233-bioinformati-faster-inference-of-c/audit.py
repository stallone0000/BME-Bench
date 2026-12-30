"""Independent constant-epoch test with exponential actions and complex perturbations."""

import numpy as np
from scipy.linalg import expm
from sfs import lift_cm_aux, lift_cm
from sfs.lift import comp, panels, objective, chain, pulse
from sfs.migration import terms

ns = (6, 5)
aux = lift_cm_aux(dict(A=7, B=6), [("A", "B"), ("B", "A")])
dr, mi, mu = terms(aux)


def block(pair):
    return np.kron(
        *(pair[k].toarray() if k in pair else np.eye(n + 1) for k, n in zip("AB", ns))
    )


op = np.array([block(v) for v in dr] + [block(a) + block(b) for a, b in mi])
b = sum(map(block, mu))[:, 0]
timing = np.array(
    [
        [160, 2200, 7000, 0.0002, 0.00003],
        [450, 6500, 3400, 0.00004, 0.00018],
        [220, 9900, 4400, 0.00007, 0.00012],
    ]
)


def propagate(t):
    h = np.eye(43, dtype=complex)
    for dt, na, nb, ab, ba in t[::-1]:
        z = np.zeros_like(h)
        z[:-1, :-1] = np.einsum("ijk,i->jk", op, [0.25 / na, 0.25 / nb, ab, ba])
        z[:-1, -1] = b
        h = expm(z * dt) @ h
    return np.c_[h[1:-2, 1:-2], h[1:-2, -1]]


X, F = lift_cm(aux, timing[:, [0, 1, 1, 2, 2, 3, 3, 4, 4]])
for i in range(5):
    tab = timing.astype(complex)
    if i:
        tab[:, i] *= np.exp(1j * 1e-12)
    value = propagate(tab)
    truth = value.imag / 1e-12 if i else value.real
    err = np.max(abs(truth - np.c_[X[i], F[i]]) / (1 + abs(truth)))
    print(i, err)
    assert err < 2e-8
rng = np.random.default_rng(853)
z = rng.normal(size=(2, 40, 8))
v = rng.normal(size=z.shape)
from grade import advance, exchange, LOCK_MAX
from pathlib import Path
from zipfile import ZipFile
from fixtures import cases
import ast, hashlib

assert ast.dump(ast.parse(Path("/solution/lift.py").read_text())) == ast.dump(
    ast.parse(Path("/private/r1/preformat.py").read_text())
)
l, h = panels(ns)
w = l[:, :, None] * h[:, None, :]
factor = np.linalg.norm(w * X, axis=(1, 2), keepdims=True) / w
data = l, h, X / factor
loss = objective(ns, X, F, l, h)


def cost(z):
    res, grad, *_ = comp(z, data)
    val, dy = loss(X - res * factor, 8)
    return val, grad(-dy * factor)


analytic = cost(z)[1] @ v.ravel()
fd = (cost(z + 1e-6 * v)[0] - cost(z - 1e-6 * v)[0]) / 2e-6
print("joint six-cycle derivative", analytic, fd)
assert np.isclose(analytic, fd, rtol=1e-7)
root = Path("/private/r1")
for group, seed in [
    ("dev", 33017),
    ("validation", int((root / "validation.seed").read_text())),
]:
    path = root / (group + ".npz")
    for entry in ZipFile(path).infolist():
        assert entry.date_time == (1980, 1, 1, 0, 0, 0)
    data = np.load(path, allow_pickle=False)
    assert set(data["regimes"]) == set(LOCK_MAX)
    peak = 0
    for i, (name, ns, r, e, pr) in enumerate(cases(seed)):
        key = f"h{i:02d}_"
        assert np.array_equal(e, data[key + "epochs"]) and np.array_equal(
            pr, data[key + "probes"]
        )
        assert tuple(data[key + "ns"]) == ns and int(data[key + "rank"]) == r
        assert data["regimes"][i] == name
        d = pr.shape[0]
        assert (
            8 <= r <= min(18, int(0.36 * d))
            and 1 <= pr.shape[1] <= 12
            and np.all((0 <= pr) & (pr <= 1))
        )
        assert 1 <= len(e) <= 5 and np.min(e[:, 0]) >= 50
        x, f = data[key + "T"], data[key + "F"]
        pulses = [
            pulse(ns, j % 2, p) for j, p in enumerate([0.18, 0.32, 0.08, 0.24, 0.40])
        ]
        traj, back = chain(x, f, pulses)
        t, b = x, f
        for j, p in enumerate([0.18, 0.32, 0.08, 0.24, 0.40]):
            event = exchange(ns, j % 2, p)
            assert np.max(abs(pulses[j] - event)) < 1e-14
            assert event.min() >= 0 and event.sum(0).max() <= 1 + 1e-14
            t, b = advance(x, f, t, b, event)
            ref = np.concatenate([t, b[..., None]], axis=2)
            peak = max(peak, np.max(np.abs(traj[j + 1] - ref) / (1 + np.abs(ref))))
    assert peak < 1e-10
    print(
        group,
        seed,
        hashlib.sha256(path.read_bytes()).hexdigest(),
        "peak replay discrepancy",
        peak,
    )
