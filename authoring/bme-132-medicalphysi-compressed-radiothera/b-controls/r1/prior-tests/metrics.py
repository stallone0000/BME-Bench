import numpy as np

limits = dict(
    kernel=(0.0352, 0.0376),
    fields=(0.00461, 0.00502),
    sensitivity=(0.00213, 0.00250),
    delivery=(0.00268, 0.00308),
    target=(0.0182, 0.0247),
    burden=(0.537, 0.553),
)


def banks(c):
    b, h, w = c["shape"]
    y, z = np.mgrid[-1 : 1 : complex(h), -1 : 1 : complex(w)]
    p = np.kron(
        np.eye(b),
        np.stack([np.ones_like(y), np.exp(-1.8 * (z * z + y * y)), z, y])
        .reshape(4, -1)
        .T,
    )
    g = []
    for k in range(4):
        v = c["cc"] * (c["region"] == k)
        off = c["xyz"] - np.average(c["xyz"], axis=0, weights=v)
        g.extend([v, *(v * off.T)])
    g = np.column_stack(g)
    return p / np.linalg.norm(p, axis=0), g / np.linalg.norm(g, axis=0)


def tail(x, v):
    order = np.argsort(-x)
    remaining = 0.1 * v.sum() - np.r_[0.0, np.cumsum(v[order])[:-1]]
    return np.minimum(v[order], remaining.clip(0)) @ x[order] / (0.1 * v.sum())


def evaluate(c, A, S, H, W, commands, mapped, lifted):
    R = c["rx"]
    F = c["fractions"]
    u = R / F
    b, h, w = c["shape"]
    r = c["region"]
    masks = [r == k for k in range(4)]
    x = np.asarray(commands) / u
    z = np.asarray(mapped) / u
    full = z @ A.T
    pred = np.asarray(lifted) / u
    sweep = np.maximum(0, np.diff(x.reshape(F, b, h, w), axis=-1, prepend=0.0)).sum(-1)
    checks = dict(
        fluence=np.all(x.max(1) > 0),
        windows=np.all(sweep <= c["windows"][:, :, None] + 1e-7),
        predicted=pred.min() >= -1e-7,
    )
    stats = dict(
        sweep=float(np.max(sweep - c["windows"][:, :, None])),
        peak=float(max(full.max(), pred.max())),
    )
    for name, d in [("full", full), ("compressed", pred)]:
        course = d.mean(0)
        checks[name + "_peak"] = d.max() <= 1.28 + 1e-7
        checks[name + "_max"] = np.all(course <= c["max_gy"][r] / R + 1e-7)
        for k in (1, 2):
            mask = masks[k]
            v = c["cc"][mask]
            ab = c["ab"][k - 1]
            bio = np.mean(d[:, mask] * (ab + u * d[:, mask]) / (ab + u), axis=0)
            avg = np.average(course[mask], weights=v)
            high = tail(bio, v)
            checks[name + "_mean" + str(k)] = avg <= c["mean_gy"][k - 1] / R + 1e-7
            checks[name + "_hot" + str(k)] = high <= c["hot"][k - 1] + 1e-7
            stats[name + str(k)] = [float(avg), float(high)]
    t = full[:, masks[0]]
    target = t.mean(0)
    checks.update(
        floor=target.min() >= 0.90,
        coverage=20 * sum(target >= 0.95) >= 19 * len(target),
    )
    stats.update(
        floor=float(target.min()),
        coverage=float(np.mean(target >= 0.95)),
        daily=t.mean(1).tolist(),
    )
    P, G = banks(c)
    E = A - (S.toarray() + H @ W)

    def ratio(a, b):
        return np.linalg.norm(a) / np.linalg.norm(b)

    X, Y = [np.mean(np.diff(x.reshape(F, b, h, w), axis=j) ** 2) for j in (3, 2)]
    m = [np.mean(full[:, q] ** 2) for q in masks[1:]]
    values = dict(
        kernel=ratio(E, A),
        fields=ratio(E @ P, A @ P),
        sensitivity=ratio(E.T @ G, A.T @ G),
        target=np.sqrt(
            np.mean((target - 1) ** 2)
            + 0.05 * np.mean(np.var(t, axis=1))
            + 0.002 * np.mean((t - 1) ** 2)
        ),
        burden=np.sqrt(np.dot(m, [0.4, 0.32, 0.28]) + 2 * (0.6 * X + 0.4 * Y)),
    )
    if np.linalg.norm(full) > 0:
        rays = (z[:, None, :] * np.eye(b).repeat(h * w, axis=1)).reshape(F * b, -1)
        values["delivery"] = ratio(E @ rays.T, A @ rays.T)
    else:
        checks["zero_dose"] = False
    if not np.isfinite(list(values.values())).all() or not np.isfinite(pred).all():
        raise ValueError("nonfinite")
    return (
        {k: float(values[k]) for k in limits if k in values},
        [k for k, v in checks.items() if not v],
        stats,
    )
