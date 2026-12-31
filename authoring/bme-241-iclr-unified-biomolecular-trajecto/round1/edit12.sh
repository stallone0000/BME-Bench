cat >> recovery.py <<'PY'


def _separate(points, reference):
    """Resolve inter-chain clashes by minimal rigid translations."""
    for _ in range(60):
        largest = 0.
        for a in range(4):
            for b in range(a+1, 4):
                vec = points[:, a, :, None] - points[:, b, None, :]
                square = np.sum(vec**2, axis=-1).reshape(-1, 169)
                index = square.argmin(axis=-1)
                frames = np.flatnonzero(square[np.arange(len(points)), index] < 3.000001**2)
                if len(frames):
                    i, j = index[frames] // 13, index[frames] % 13
                    direction = vec[frames, i, j]
                    distance = np.linalg.norm(direction, axis=-1)
                    zero = distance < 1e-9
                    direction[zero] = reference[a, i[zero]] - reference[b, j[zero]]
                    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
                    shift = 0.51 * (3.000002 - distance)
                    points[frames, a] += (shift[:, None] * direction)[:, None]
                    points[frames, b] -= (shift[:, None] * direction)[:, None]
                    largest = max(largest, shift.max())
        if largest == 0.:
            return points
    # A separating direction through chain centroids also handles pathological
    # overlaps of near-identical rigid chains.
    for k in range(len(points)):
        delta = points[k, :, None, :, None] - points[k, None, :, None, :]
        distance = np.sum(delta**2, axis=-1)
        if any(np.min(distance[a, b]) < 3.00000001**2 for a in range(4) for b in range(a)):
            center = points[k].mean(axis=1)
            direction = reference.mean(axis=1)
            direction -= direction.mean(axis=0)
            for _ in range(30):
                center += direction
                trial = points[k] - points[k].mean(axis=1, keepdims=True) + center[:, None]
                if all(np.min(np.sum((trial[a, :, None] - trial[b, None, :])**2, axis=-1))
                       >= 3.00000001**2 for a in range(4) for b in range(a)):
                    points[k] = trial
                    break
    return points


def reconstruct(ref, bank, y0, yt, t, sigma, mask):
    f = len(y0)
    ref = ref.reshape(4, 13, 3)
    bundle = _Bundle(ref, bank.reshape(-1, 4, 13, 3))
    visible = mask.reshape(f, 1, 4, 13)
    time = t.ravel()
    origin = np.sum(y0 * mask[..., None], axis=1) / mask.sum(axis=1, keepdims=True).clip(1)
    endpoint = y0 + (yt - y0) / t
    data = np.stack((y0 - origin[:, None], endpoint - origin[:, None]), axis=1)
    data = data.reshape(f, 2, 4, 13, 3)
    noise = np.stack((np.full(f, np.sqrt(0.5)), sigma*np.sqrt((1-time)/time)), axis=1)
    noise = noise.clip(0.035)
    mean, observed, wc, wr, gain = _calibrate(bundle.local, data, visible, noise)
    pose, translation = _initial_frame(bundle, mean, observed, wc, gain)
    wc *= np.mean(gain**2, axis=1)[:, None, None]
    # Fold unresolved thermal perturbations into the observation precision.
    wc /= 1 + 0.075**2 * wc
    wr = np.linalg.solve(_I + 0.024**2 * wr, wr)
    state = np.zeros((f+1, 7))
    pitch = np.full((f+1, 4), 0.14)
    ar = np.array([-1.47, 0.57])
    process = 1 / np.minimum(0.42, 1.4 / bundle.scale)**2
    goal = np.zeros_like(state)
    prior = np.broadcast_to(np.r_[np.full(3, 0.35), np.full(4, 1.05)], state.shape).copy()
    for iteration in range(16):
        center, orientation, linear, angular = bundle.shape(state, pitch)
        h, back = _profile(mean, wc, wr, np.stack((center[:-1], center[1:]), axis=1),
                           (observed, np.stack((orientation[:-1], orientation[1:]), axis=1)),
                           np.stack((linear[:-1], linear[1:]), axis=1),
                           np.stack((angular[:-1], angular[1:]), axis=1),
                           pose, translation, max(0.11, 0.33 * 0.68**iteration), iteration)
        if iteration in (5, 10):
            ar, process = _dynamics(state[:, :3], bundle.scale, ar, process)
        if iteration == 7:
            goal[:, 3:] = _switches(h, state, 2.72)
            prior[:, 3:] = np.where(goal[:, 3:] == 0, 3600., 4.1)
        dx = _band_step(h, state, prior, goal, ar, process)
        delta = np.concatenate((dx[:-1], dx[1:]), -1)
        frame_step = back[..., -1] - (back[..., :-1] @ delta[..., None])[..., 0]
        alpha = min(1., 0.20 / np.max(np.linalg.norm(frame_step[:, :3], axis=-1)).clip(1e-9))
        state += alpha * dx
        translation += alpha * frame_step[:, 3:]
        pose = _rotation(alpha * frame_step[:, :3]) @ pose

    state[:, 3:] *= goal[:, 3:] != 0
    center, orientation, _, _ = bundle.shape(state, pitch)
    points = bundle.local @ orientation[1:].swapaxes(-1, -2) + center[1:, :, None, :]
    points = _separate(points, ref)
    shift = origin + gain * translation
    return (points @ pose[:, None].swapaxes(-1, -2) + shift[:, None, None]).reshape(f, 52, 3)
PY
python3 - <<'PY'
from pathlib import Path
p = Path('interpolant_matcher.py')
s = p.read_bytes()
s = s.replace(b'        raise NotImplementedError("missing conditional decoder")', b'''        from recovery import reconstruct

        endpoint = reconstruct(ref, bank, y0, yt, t, sigma, mask)
        velocity = self.expectation_on_vel(yt, y0, endpoint, t, sigma)
        den = self.expectation_on_den(yt, y0, y0 + velocity, t, sigma)
        return velocity, den''')
p.write_bytes(s)
PY
