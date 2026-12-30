"""Independent loops for the course metrics and hard checks on arbitrary commands."""

import numpy as np
from engine.factors import split
from engine.optimization import Optimization
from fields import generate, observe
from metrics import evaluate


def check(i):
    c, A, view = generate(i)
    S, H, W = split(A, c["threshold_perc"], c["rank"])
    B = S.toarray() + H @ W
    E = A - B
    rng = np.random.default_rng(183 + 17 * i)
    m, n = A.shape
    b, h, w = c["shape"]
    F = c["fractions"]
    R = c["rx"]
    u = R / F
    ids = np.arange(n).reshape(b, h, w)
    masks = [c["region"] == k for k in range(4)]
    v = c["cc"]

    def panel_energy(mat):
        tot = 0.0
        for panel in ids:
            for f in (
                lambda y, z: 1,
                lambda y, z: np.exp(-1.8 * (z * z + y * y)),
                lambda y, z: z,
                lambda y, z: y,
            ):
                p = np.array(
                    [
                        f(2 * r / (h - 1) - 1, 2 * l / (w - 1) - 1)
                        for r in range(h)
                        for l in range(w)
                    ]
                )
                tot += np.sum((mat[:, panel.ravel()] @ p) ** 2) / (p @ p)
        return tot

    def adjoint_energy(mat):
        tot = 0.0
        for mask in masks:
            vol = v[mask]
            offsets = [coord - coord @ vol / vol.sum() for coord in c["xyz"][mask].T]
            for p in [vol] + [vol * off for off in offsets]:
                tot += np.sum((p @ mat[mask]) ** 2) / (p @ p)
        return tot

    def tail(values, cc):
        rest = total = cc.sum() / 10
        mass = 0.0
        for score, volume in sorted(zip(values, cc), reverse=True):
            take = min(rest, volume)
            mass += take * score
            rest -= take
            if rest <= 0:
                break
        return mass / total

    model = Optimization(c)
    model.create_problem(S, H, W, [1.0] * 6)
    x = rng.uniform(0.04, 0.34, (F, n)) * u
    # Alternate saturated maps and low, feasible sweep profiles.
    if i % 2 == 0:
        x = (
            np.broadcast_to(c["windows"][:, :, None, None] * 0.75 * u, (F, b, h, w))
            .reshape(F, n)
            .copy()
        )
    mapped = []
    lifted = []
    d = []
    e = []
    xx = []
    yy = []
    sweeps = []
    aenergy = eenergy = 0.0
    for t in range(F):
        T = observe(i, t, c, view)
        assert T.min() >= 0 and np.count_nonzero(T, axis=0).max() <= 4
        z = T @ x[t]
        mapped.append(z)
        model.vars["x"].value = z
        model.vars["Wx"].value = W @ z
        lifted.append(model.dose.value)
        d.append(A @ z / u)
        e.append(B @ z / u)
        for j, panel in enumerate(ids):
            block = panel.ravel()
            gains = T[np.ix_(block, block)].sum(0)
            assert 0.7 <= min(gains) <= max(gains) <= 1.2 and np.ptp(gains) < 1e-12
            np.testing.assert_allclose(T[:, block].sum(0), gains, atol=1e-14, rtol=0)
            aenergy += np.sum((A[:, block] @ z[block]) ** 2)
            eenergy += np.sum((E[:, block] @ z[block]) ** 2)
            vals = x[t, panel] / u
            for row in vals:
                sweeps.append(
                    row[0]
                    + sum(max(0, y - x0) for x0, y in zip(row, row[1:]))
                    - c["windows"][t, j]
                )
                xx.extend((y - x0) ** 2 for x0, y in zip(row, row[1:]))
            for col in vals.T:
                yy.extend((y - x0) ** 2 for x0, y in zip(col, col[1:]))
    np.testing.assert_allclose(np.stack(e) * u, lifted, rtol=0, atol=1e-12)
    d, e = map(np.stack, (d, e))
    scores, errors, stats = evaluate(c, A, S, H, W, x, mapped, lifted)
    expected = set()
    if max(sweeps) > 1e-7:
        expected.add("windows")
    if e.min() < -1e-7:
        expected.add("predicted")
    np.testing.assert_allclose(max(sweeps), stats["sweep"], rtol=0, atol=1e-12)
    for name, path in [("full", d), ("compressed", e)]:
        if path.max() > 1.2800001:
            expected.add(name + "_peak")
        course = path.sum(0) / F
        if any(
            course[q].max() > maxgy / R + 1e-7 for q, maxgy in zip(masks, c["max_gy"])
        ):
            expected.add(name + "_max")
        for k in (1, 2):
            q = masks[k]
            mean = v[q] @ course[q] / v[q].sum()
            a = c["ab"][k - 1]
            physical = u * path[:, q]
            hot = tail(
                np.sum(physical + physical**2 / a, axis=0) / (R * (1 + u / a)), v[q]
            )
            np.testing.assert_allclose(
                [mean, hot], stats[name + str(k)], atol=1e-12, rtol=0
            )
            if hot > c["hot"][k - 1] + 1e-7:
                expected.add(name + "_hot" + str(k))
            if mean > c["mean_gy"][k - 1] / R + 1e-7:
                expected.add(name + "_mean" + str(k))
    t = d[:, masks[0]]
    target = t.sum(0) / F
    if min(target) < 0.9:
        expected.add("floor")
    if (target >= 0.95).mean() < 0.95:
        expected.add("coverage")
    assert set(errors) == expected
    spread = sum(((row - row.mean()) ** 2).mean() for row in t) / F
    cost = ((target - 1) ** 2).mean() + 0.05 * spread + 0.002 * ((t - 1) ** 2).mean()
    norm = sum(
        weight * np.sum(d[:, q] ** 2) / (F * q.sum())
        for q, weight in zip(masks[1:], [0.4, 0.32, 0.28])
    )
    ref = np.sqrt(
        [
            np.sum(E**2) / np.sum(A**2),
            panel_energy(E) / panel_energy(A),
            adjoint_energy(E) / adjoint_energy(A),
            eenergy / aenergy,
            cost,
            norm + 1.2 * np.mean(xx) + 0.8 * np.mean(yy),
        ]
    )
    np.testing.assert_allclose(list(scores.values()), ref, atol=1e-12, rtol=0)


for i in range(12):
    check(i)
print(
    "12 courses, 60 transfers. All six scores, hard checks, volume splits and lifted doses matched. Absolute tolerance 1e-12."
)
