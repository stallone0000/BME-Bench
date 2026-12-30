from scipy.linalg import solve_banded, solveh_banded
from threadpoolctl import threadpool_limits

n = len(tokens)
if not n:
    return np.empty((0, 6))

def neighbors(values):
    result = np.zeros_like(values)
    result[1:] += values[:-1]
    result[:-1] += values[1:]
    return result

with threadpool_limits(limits=1, user_api='blas'):
    adj1, adj2 = graph.get_adj().detach().numpy().astype(np.float64)
    maps1, maps2 = adj1 @ lead, adj2 @ lead
    readout = graph.spatialLayer.weight.detach().numpy()[:, 0, :, 0].astype(np.float64)
    readout2 = readout @ adj2
    temporal = graph.firstLayer[1].weight.detach().numpy()[:, 0, 0].astype(np.float64)
    center, edge = temporal[:, 4], temporal[:, 3]
    linear = graph.GE1.layers[0].linear.weight.detach().numpy().astype(np.float64)
    main, cross = linear[0, 0], linear[0, 1]
    direct = readout @ lead
    index = np.arange(12)
    following = (index + 1) % 12

    def forward(z, jacobian=False):
        nearby = neighbors(z)

        # Each feature uses its own three-tap temporal filter.
        def filter_maps(maps):
            raw = (z @ maps.T)[:, None, :] * center[None, :, None]
            raw += (nearby @ maps.T)[:, None, :] * edge[None, :, None]
            return main * raw + cross * raw[:, following]

        mixed1, mixed2 = filter_maps(maps1), filter_maps(maps2)
        positive1, positive2 = np.maximum(mixed1, 0), np.maximum(mixed2, 0)
        pred = (z @ direct.T) * center + (nearby @ direct.T) * edge
        pred += 0.5 * np.einsum('tfc,fc->tf', positive1, readout)
        pred += 0.5 * np.einsum(
            'tfc,fc->tf', main * positive2 + cross * positive2[:, following], readout2
        )
        if not jacobian:
            return pred
        first = ((mixed1 > 0) * readout) @ maps1
        second = ((mixed2 > 0) * readout2) @ maps2
        successor = ((mixed2[:, following] > 0) * readout2) @ maps2
        same_feature = 0.5 * (first + main * second)
        next_feature = (0.5 * cross) * successor

        def time_jacobian(taps):
            shifted = taps[following][None, :, None]
            twice_shifted = taps[following[following]][None, :, None]
            out = (main * same_feature + direct) * taps[None, :, None]
            out += (cross * np.roll(same_feature, 1, axis=2) + main * next_feature) * shifted
            out += cross * np.roll(next_feature, 1, axis=2) * twice_shifted
            return out

        current, adjacent = time_jacobian(center), time_jacobian(edge)
        return pred, current, adjacent

    def invert():
        # Solve on the active linear segments to get a second initialization.
        z = tokens.copy()
        for _ in range(9):
            pred, current, adjacent = forward(z, True)
            error = tokens - pred
            norm = np.linalg.norm(error)
            if norm <= 3e-6 * np.sqrt(n):
                break
            bandwidth = min(23, n * 12 - 1)
            band = np.zeros((2 * bandwidth + 1, n * 12))
            for j in range(12):
                for k in range(12):
                    row = bandwidth + j - k
                    band[row, k::12] = current[:, j, k]
                    if n > 1:
                        band[row + 12, k:-12:12] = adjacent[1:, j, k]
                        band[row - 12, k+12::12] = adjacent[:-1, j, k]
            try:
                change = solve_banded((bandwidth, bandwidth), band, error.ravel(),
                                      check_finite=False).reshape(n, 12)
            except np.linalg.LinAlgError:
                break
            for step in (1.0, 0.5, 0.25, 0.125):
                candidate = z + step * change
                if np.linalg.norm(tokens - forward(candidate)) < norm:
                    z = candidate
                    break
            else:
                break

        return z

    harmonics = np.arange(1, 4)

    def harmonic_state(state):
        phase = state[:, (0, 2), None] * harmonics
        cosines, sines = np.cos(phase), np.sin(phase)
        unit = np.stack((cosines, sines), axis=-1).reshape(n, 2, 6)
        amplitudes = state[:, (1, 3), None]
        derivative = (np.stack((-sines, cosines), axis=-1)
                      * harmonics[None, None, :, None]).reshape(n, 2, 6)
        z = (amplitudes * unit).reshape(n, 12)
        tangent = np.zeros((n, 12, 4))
        tangent[:, :6, 0] = derivative[:, 0] * amplitudes[:, 0]
        tangent[:, :6, 1] = unit[:, 0]
        tangent[:, 6:, 2] = derivative[:, 1] * amplitudes[:, 1]
        tangent[:, 6:, 3] = unit[:, 1]
        return z, tangent

    grid = np.linspace(-np.pi, np.pi, 96, endpoint=False)
    phases = grid[:, None] * harmonics
    templates = np.stack((np.cos(phases), np.sin(phases)), axis=-1).reshape(-1, 6)

    def initialize(coefficients):
        projection = coefficients.reshape(n, 2, 6) @ templates.T
        best = np.argmax(projection, axis=2)
        amplitude = np.take_along_axis(projection, best[..., None], axis=2)[..., 0] / 3
        state = np.empty((n, 4))
        state[:, (0, 2)] = grid[best]
        state[:, (1, 3)] = np.clip(amplitude, 0.25, 1.55)
        return state

    def fit(state, iterations):
        for _ in range(iterations):
            z, tangent = harmonic_state(state)
            pred, middle, edge_jac = forward(z, True)
            error = tokens - pred
            loss = np.linalg.norm(error)
            if loss <= 1e-6 * np.sqrt(n):
                break
            middle = middle @ tangent
            prev = np.zeros_like(middle)
            next_ = np.zeros_like(middle)
            prev[1:] = edge_jac[1:] @ tangent[:-1]
            next_[:-1] = edge_jac[:-1] @ tangent[1:]

            def inner(left, right):
                return left.transpose(0, 2, 1) @ right

            diag = inner(middle, middle)
            diag[:-1] += inner(prev[1:], prev[1:])
            diag[1:] += inner(next_[:-1], next_[:-1])
            off1 = inner(middle[1:], prev[1:]) + inner(next_[:-1], middle[:-1])
            off2 = inner(next_[1:-1], prev[1:-1])
            rhs = inner(middle, error[..., None])[..., 0]
            rhs[:-1] += inner(prev[1:], error[1:, :, None])[..., 0]
            rhs[1:] += inner(next_[:-1], error[:-1, :, None])[..., 0]
            # Each residual reaches one neighboring time row in either direction.
            band = np.zeros((12, n * 4))
            for j in range(4):
                for k in range(4):
                    if j >= k:
                        band[j-k, k::4] = diag[:, j, k]
                    band[4+j-k, k:-4:4] = off1[:, j, k]
                    if n > 1:
                        band[8+j-k, k:-8:4] = off2[:, j, k]
            band[0] += 0.0001
            change = solveh_banded(band, rhs.ravel(), lower=True,
                                   check_finite=False).reshape(n, 4)
            factor = min(1.0, 0.30 / max(1e-12, np.max(np.abs(change))))
            for fraction in (1.0, 0.5, 0.25):
                candidate = state + (factor * fraction) * change
                candidate[:, (1, 3)] = np.clip(candidate[:, (1, 3)], 0.15, 1.6)
                if np.linalg.norm(tokens - forward(harmonic_state(candidate)[0])) < loss:
                    state = candidate
                    break
            else:
                break
        error = tokens - forward(harmonic_state(state)[0])
        return state, np.linalg.norm(error)

    state, loss = fit(initialize(tokens), 14)
    if loss > 5e-5 * np.sqrt(n):
        alternate, alternate_loss = fit(initialize(invert()), 18)
        if alternate_loss < loss:
            state = alternate
        # Reinitialize isolated wrong phase branches using nearby
        # samples from the same continuous bout.
        latents = harmonic_state(state)[0]
        errors = np.linalg.norm(tokens - forward(latents), axis=1)
        good = errors < max(1e-4, 5 * np.median(errors))
        if np.any(good) and not np.all(good):
            t = np.arange(n)
            interpolated = state.copy()
            for j in (0, 2):
                interpolated[~good, j] = np.interp(t[~good], t[good], np.unwrap(state[good, j]))
                interpolated[~good, j+1] = np.interp(t[~good], t[good], state[good, j+1])
            candidate, candidate_loss = fit(interpolated, 18)
            if candidate_loss < np.linalg.norm(errors):
                state = candidate

phases = state[:, (0, 2), None] * np.arange(1, 5)
oscillation = np.stack((np.cos(phases), np.sin(phases)), axis=-1).reshape(n, 2, 8)
angles = atlas[:, 0] + state[:, (1, 3), None] * np.einsum(
    'tsh,shj->tsj', oscillation, atlas[:, 1:]
)
angles = np.clip(angles.reshape(n, 6), -95, 95)
# The upper and lower Lipschitz envelopes preserve valid traces
# and symmetrically correct any excursions past the velocity limit.
speed = 6.999999999
if np.any(np.abs(np.diff(angles, axis=0)) > speed):
    ramp = speed * np.arange(n)[:, None]
    upper = np.minimum(np.minimum.accumulate(angles - ramp, axis=0) + ramp,
                       np.minimum.accumulate((angles + ramp)[::-1], axis=0)[::-1] - ramp)
    lower = np.maximum(np.maximum.accumulate(angles + ramp, axis=0) - ramp,
                       np.maximum.accumulate((angles - ramp)[::-1], axis=0)[::-1] + ramp)
    angles = np.clip(0.5 * (upper + lower), -95, 95)
return angles
