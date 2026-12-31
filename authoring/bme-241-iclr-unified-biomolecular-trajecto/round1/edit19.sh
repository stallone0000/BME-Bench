python3 - <<'PY'
from pathlib import Path
p=Path('recovery.py')
s=p.read_text().replace('def _initial_frame(bundle, mean, rot, wc, gains):','def _initial_frame(bundle, mean, rot, wc):').replace('_initial_frame(bundle, mean, observed, wc, gain)','_initial_frame(bundle, mean, observed, wc)')
a=s.index('def _separate(')
b=s.index('def reconstruct',a)
s=s[:a]+'''def _separate(points):
    """Resolve inter-chain clashes using only rigid translations."""
    active = np.arange(len(points))
    for _ in range(35):
        trial = points[active].copy()
        changed = np.zeros(len(active), dtype=bool)
        for a in range(4):
            for b in range(a+1, 4):
                vec = trial[:, a, :, None] - trial[:, b, None, :]
                square = np.sum(vec**2, axis=-1).reshape(-1, 169)
                index = square.argmin(axis=-1)
                rows = np.flatnonzero(square[np.arange(len(trial)), index] < 3.000001**2)
                if len(rows):
                    direction = vec[rows, index[rows] // 13, index[rows] % 13]
                    distance = np.linalg.norm(direction, axis=-1)
                    direction[distance < 1e-10] = (1., 0., 0.)
                    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
                    shift = 0.53 * (3.00002 - distance)
                    trial[rows, a] += (shift[:, None] * direction)[:, None]
                    trial[rows, b] -= (shift[:, None] * direction)[:, None]
                    changed[rows] = True
        points[active] = trial
        active = active[changed]
        if not len(active):
            break
    for k in active:
        x = points[k, :, :, 0]
        order = np.argsort(x.mean(axis=-1))
        shift = np.zeros(4)
        for a, b in zip(order[:-1], order[1:]):
            shift[b] = max(0., x[a].max() + shift[a] + 3.00001 - x[b].min())
        points[k, :, :, 0] += (shift - shift.mean())[:, None]
    return points


def _learn_pitch(bundle, state, goal, pose, observed, weights, pitch):
    _, orientation, _, _ = bundle.shape(state, pitch)
    prediction = pose[:, None, None] @ np.stack((orientation[:-1], orientation[1:]), axis=1)
    axis = (prediction @ bundle.axis[..., None])[..., 0]
    slide = np.stack((state[:-1, 3:], state[1:, 3:]), axis=1)
    j = axis * slide[..., None]
    innovation = _log(observed @ prediction.swapaxes(-1, -2))
    information = np.sum(j * (weights @ j[..., None])[..., 0], axis=-1)
    residual = np.sum(j * (weights @ innovation[..., None])[..., 0], axis=-1)
    den = np.zeros_like(pitch)
    num = np.zeros_like(pitch)
    den[:-1] += information[:, 0]
    den[1:] += information[:, 1]
    num[:-1] += residual[:, 0] + pitch[:-1] * information[:, 0]
    num[1:] += residual[:, 1] + pitch[1:] * information[:, 1]
    base = np.clip((num.sum() + 2250 * 0.14) / (den.sum() + 2250), 0.105, 0.18)
    for c in range(4):
        edges = np.r_[0, np.flatnonzero(np.diff(goal[:, c]) != 0) + 1, len(goal)]
        for start, stop in zip(edges[:-1], edges[1:]):
            if goal[start, c] != 0:
                pitch[start:stop, c] = np.clip(
                    (num[start:stop, c].sum() + 3300*base) /
                    (den[start:stop, c].sum() + 3300), 0.10, 0.185)


'''+s[b:]
s=s.replace('for iteration in range(16):','for iteration in range(17):\n        if iteration in (11, 14):\n            _learn_pitch(bundle, state, goal[:, 3:], pose, observed, wr, pitch)')
s=s.replace('((pose[:, None].swapaxes(-1, -2) @ observed[:, 0]) @\n                            bundle.axis[..., None])[..., 0]', '(orientation[:-1] @ bundle.axis[..., None])[..., 0]')
a=s.index('    if True:')
b=s.index('    state[:, 3:]',a)
s=s[:a]+s[b:]
s=s.replace('_separate(points, ref)','_separate(points)')
p.write_text(s)
PY
