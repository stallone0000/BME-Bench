set -eu
cat > reconstruction.py <<'PY'
"""Inference for the registered two-readout negative binomial model."""
import numpy as np
from numba import njit
from scipy.linalg import eigh
from scipy.special import softmax


def count_likelihood(counts, depth, pairs, band, composition, theta, capture):
    """Likelihood under each of the four independent two-band swaps."""
    n = len(counts)
    states = len(composition)
    slots = pairs.reshape(-1, 2)
    partner = slots[:, ::-1].reshape(-1)
    order = slots.reshape(-1)
    result = np.empty((n, 4, states))
    # Group by capture profile and depth so that the counts enter as a matrix
    # multiplication against shared negative binomial natural parameters.
    for lot in range(len(capture[1])):
        for level in np.unique(depth):
            cells = order[(capture[0] == lot) & (depth[order] == level)]
            if not len(cells):
                continue
            likelihood = []
            for readout in range(2):
                use = band == readout
                size = theta[use]
                mu = np.maximum(
                    level * capture[1][lot, use] * composition[:, use], 1e-100
                )
                log_norm = np.log1p(mu / size)
                natural = (np.log(mu / size) - log_norm).T.copy()
                offset = -log_norm @ size
                observed = np.concatenate((counts[cells][:, use], counts[partner[cells]][:, use]))
                likelihood.append((observed @ natural + offset).reshape(2, len(cells), states))
            for swap in range(4):
                result[cells, swap] = likelihood[0][swap // 2] + likelihood[1][swap % 2]
    return scale_likelihood(result)


@njit
def scale_likelihood(log_likelihood):
    for i in range(len(log_likelihood)):
        block = log_likelihood[i]
        maximum = np.max(block)
        for orientation in range(block.shape[0]):
            for state in range(block.shape[1]):
                block[orientation, state] = np.exp(max(-650., block[orientation, state] - maximum))
    return log_likelihood


@njit
def cartridge_pass(table, cavity, pairs, tags, transitions):
    """Sum over the partner cell and run forward-backward on each cartridge."""
    n, _, width = table.shape
    message = np.empty((n, width))
    cycles = pairs.shape[1]
    swaps = np.empty((len(pairs), cycles, 2))
    flips = np.zeros((len(pairs), 2))
    for c in range(len(pairs)):
        transition = transitions[c]
        emission = np.empty((cycles, 4))
        lane_sum = np.empty((cycles, 2, 4))
        for t in range(cycles):
            for s in range(4):
                for a in range(2):
                    i = pairs[c, t, a]
                    total = 0.
                    for k in range(width):
                        total += cavity[i, k] * table[i, s, k]
                    lane_sum[t, a, s] = max(total, 1e-280)
                emission[t, s] = (np.log(lane_sum[t, 0, s]) +
                                  np.log(lane_sum[t, 1, s]) + np.log(tags[c, t, s]))
            emission[t] = np.exp(np.maximum(emission[t] - np.max(emission[t]), -650.))

        left = np.empty((cycles, 4))
        left[0] = 0.25
        for t in range(1, cycles):
            incoming = left[t - 1] * emission[t - 1]
            incoming /= incoming.sum()
            left[t] = incoming @ transition

        right = np.ones(4)
        for t in range(cycles - 1, -1, -1):
            outside = left[t] * right
            orientation = outside * emission[t]
            orientation /= orientation.sum()
            swaps[c, t, 0] = orientation[2] + orientation[3]
            swaps[c, t, 1] = orientation[1] + orientation[3]
            for a in range(2):
                i = pairs[c, t, a]
                other = outside * tags[c, t] * lane_sum[t, 1 - a]
                other /= other.sum()
                maximum = 0.
                for k in range(width):
                    value = 0.
                    for s in range(4):
                        value += other[s] * table[i, s, k]
                    message[i, k] = value
                    maximum = max(maximum, value)
                message[i] /= maximum

            if t > 0:
                backward = emission[t] * right
                backward /= backward.sum()
                previous = left[t - 1] * emission[t - 1]
                previous /= previous.sum()
                total = 0.
                first = 0.
                second = 0.
                for s in range(4):
                    for z in range(4):
                        mass = previous[s] * transition[s, z] * backward[z]
                        total += mass
                        if s // 2 != z // 2:
                            first += mass
                        if s % 2 != z % 2:
                            second += mass
                flips[c, 0] += first / total
                flips[c, 1] += second / total
                right = transition @ backward
    return message, swaps, flips


@njit
def track_pass(emission, paths, transition, base, redraw):
    """Return cavity messages and expected redraws across open-track edges."""
    length = paths.shape[1]
    size = len(base)
    message = np.empty_like(emission)
    jumps = np.zeros(size)
    for path in paths:
        left = np.empty((length, size))
        left[0] = base
        for t in range(1, length):
            incoming = left[t - 1] * emission[path[t - 1]]
            incoming /= incoming.sum()
            left[t] = incoming @ transition
        right = np.ones(size)
        for t in range(length - 1, -1, -1):
            outgoing = left[t] * right
            message[path[t]] = outgoing / outgoing.sum()
            if t > 0:
                backward = emission[path[t]] * right
                backward /= backward.sum()
                right = transition @ backward
                preceding = left[t - 1] * emission[path[t - 1]]
                preceding /= preceding.sum()
                denominator = preceding @ right
                jumps += redraw * backward / denominator
    return message, jumps


def ambient_transition(base):
    """A stationary local step on the fraction grid, including its endpoints."""
    grid = np.linspace(0., 1., len(base))
    kernel = np.exp(-0.5 * ((grid[:, None] - grid) / .105) ** 2)
    scale = np.sqrt(base / kernel.sum(axis=1))
    for _ in range(20):
        scale *= np.sqrt(base / (scale * (kernel @ scale)))
    joint = scale[:, None] * kernel * scale
    joint[np.diag_indices_from(joint)] += base - joint.sum(axis=1)
    return joint / base[:, None]


class Field:
    def __init__(self, counts, depth, pairs, paths, bands, tags, profile, ambient, theta, eff):
        self.counts = counts
        self.depth = depth
        self.pairs = pairs
        self.paths = paths
        self.bands = bands
        self.profile = profile
        self.ambient = ambient
        self.theta = theta
        self.eff = eff
        self.grid = np.linspace(0., 1., 13)
        self.composition = (
            profile[:, None, :] * (1. - self.grid[None, :, None])
            + ambient * self.grid[None, :, None]
        ).reshape(-1, len(ambient))
        self.n = len(counts)
        self.shape = (self.n, 5, 3, len(self.grid))
        self.base = [np.full(5, .2), np.full(3, 1 / 3), np.ones(len(self.grid))]
        self.base[2][[0, -1]] = .5
        self.base[2] /= self.base[2].sum()
        self.persistence = [.76, .70, .82]
        self.messages = [np.broadcast_to(base, (self.n, len(base))).copy() for base in self.base]
        self.rates = np.full((len(pairs), 2), .12)
        odds = (tags[..., 1] - tags[..., 0]) * np.log(.84 / .16)
        log_tags = np.stack((np.zeros_like(odds[..., 0]), odds[..., 1],
                             odds[..., 0], odds.sum(axis=-1)), axis=-1)
        self.tags = np.exp(np.maximum(log_tags - log_tags.max(axis=-1, keepdims=True), -500.))
        self.rebuild_tracks()

    def rebuild_tracks(self):
        self.redraw = [(1 - p) * base for p, base in zip(self.persistence, self.base)]
        local = [np.eye(5), np.eye(3), ambient_transition(self.base[2])]
        self.transitions = [p * step + redraw for p, step, redraw
                            in zip(self.persistence, local, self.redraw)]

    def orientation_transition(self):
        states = np.arange(4)
        bits = np.stack((states // 2, states % 2), axis=-1)
        changed = bits[:, None, :] != bits[None, :, :]
        rate = self.rates[:, None, None, :]
        return np.ascontiguousarray(np.where(changed, rate, 1 - rate).prod(axis=-1))

    def fit_likelihood(self, labels, multiplier):
        self.table = count_likelihood(self.counts, self.depth, self.pairs, self.bands,
                                      self.composition, self.theta, (labels, multiplier))

    def iterate(self, steps, learn_at=()):
        dims = [(2, 3), (1, 3), (1, 2)]
        views = [(self.n, 5, 1, 1), (self.n, 1, 3, 1), (self.n, 1, 1, len(self.grid))]
        edges = self.paths.shape[1] * (self.paths.shape[2] - 1)
        for step in range(steps):
            factors = [m.reshape(view) for m, view in zip(self.messages, views)]
            cavity = (factors[0] * factors[1] * factors[2]).reshape(self.n, -1)
            evidence, self.swaps, flips = cartridge_pass(
                self.table, cavity, self.pairs, self.tags, self.orientation_transition()
            )
            evidence = evidence.reshape(self.shape)
            posterior = evidence * cavity.reshape(self.shape)
            posterior /= posterior.sum(axis=(1, 2, 3), keepdims=True)
            self.posterior = posterior
            if step == steps - 1:
                break
            for axis in range(3):
                first, second = (axis + 1) % 3, (axis + 2) % 3
                incoming = (evidence * factors[first] * factors[second]).sum(axis=dims[axis])
                message, jumps = track_pass(np.ascontiguousarray(incoming), self.paths[axis],
                                            self.transitions[axis], self.base[axis], self.redraw[axis])
                self.messages[axis] = .32 * self.messages[axis] + .68 * message
                if step in learn_at:
                    population = posterior.sum(axis=(0,) + dims[axis])
                    population /= population.sum()
                    rate = (jumps.sum() + 30 * (1 - self.persistence[axis])) / (edges + 30)
                    lower, upper = ((.12, .85), (.15, .84), (.12, .88))[axis]
                    self.persistence[axis] = float(np.clip(1 - rate, lower, upper))
                    if axis < 2:
                        self.base[axis] = .08 / len(population) + .92 * population
                    else:
                        smooth = np.convolve(np.pad(population, 1, mode="edge"),
                                             [.18, .64, .18], mode="valid")
                        smooth /= smooth.sum()
                        self.base[axis] = .20 * self.base[axis] + .72 * smooth + .08 / len(smooth)
            if step in learn_at:
                length = self.pairs.shape[1] - 1
                field_rate = (flips.sum() + 16 * .12) / (flips.size * length + 16)
                self.rates = np.clip((flips + 14 * field_rate) / (length + 14), .022, .42)
                self.rebuild_tracks()
PY
cat >> reconstruction.py <<'PY'

    def lot_sites(self, labels, log_multiplier):
        """Local score and information for each cartridge's log capture profile."""
        mean = self.posterior.reshape(self.n, -1) @ self.composition
        cells = self.pairs.reshape(-1)
        slots = self.pairs.reshape(-1, 2)
        partner = slots[:, ::-1].reshape(-1)
        swap = np.repeat(self.swaps.reshape(-1, 2), 2, axis=0)[:, self.bands]
        observed = (1 - swap) * self.counts[cells] + swap * self.counts[partner]
        current = log_multiplier[labels]
        mu = (mean[cells] * self.depth[cells, None] * self.eff
              * np.exp(np.repeat(current, self.pairs.shape[1] * 2, axis=0)))
        denom = 1 + mu / self.theta
        shape = (len(self.pairs), -1, len(self.theta))
        score = ((observed - mu) / denom).reshape(shape).sum(axis=1)
        info = (mu / denom).reshape(shape).sum(axis=1)
        return current * info + score, info


def initial_lot_membership(score, info):
    """Find the leading separation between cartridge residual profiles."""
    normalized = score / np.sqrt(info + 8.)
    normalized -= normalized.mean(axis=0)
    normalized = np.clip(normalized, -4, 4)
    covariance = normalized.T @ normalized
    _, basis = eigh(covariance, subset_by_index=(len(covariance) - 2, len(covariance) - 1))
    embedded = normalized @ basis
    length = (embedded ** 2).sum(axis=1)
    first = embedded[length.argmax()]
    distance = ((embedded - first) ** 2).sum(axis=1)
    second = embedded[distance.argmax()]
    third = embedded[np.minimum(distance, ((embedded - second) ** 2).sum(axis=1)).argmax()]
    centers = np.stack((first, second, third))
    labels = np.zeros(len(score), dtype=np.intp)
    for _ in range(10):
        labels = ((embedded[:, None] - centers) ** 2).sum(axis=2).argmin(axis=1)
        for k in range(3):
            if np.any(labels == k):
                centers[k] = embedded[labels == k].mean(axis=0)
    return np.eye(3)[labels]


def fit_lots(score, info, membership, steps, measured):
    """Fit three shared log multipliers with shrinkage and centering."""
    for step in range(steps):
        precision = membership.T @ info + 11.
        target = membership.T @ score
        inverse = 1 / precision
        center = (target * inverse).sum(axis=0) / inverse.sum(axis=0)
        profile = (target - center) * inverse
        profile -= profile.sum(axis=1, keepdims=True) / (measured + 4.)
        profile = np.clip(profile, -.85, .85)
        profile -= profile.mean(axis=0)
        objective = score @ profile.T - .5 * info @ (profile ** 2).T
        prior = (membership.sum(axis=0) + 2) / (len(membership) + 6)
        temperature = max(1.25, 2.6 - .22 * step)
        membership = softmax(objective / temperature + np.log(prior), axis=1)
    return profile, membership


def reconstruct(profile, theta, assay, order):
    def columns(key):
        return assay[key].numpy()[..., order]

    measured = columns("counts")[0] >= 0
    counts = np.ascontiguousarray(columns("counts")[:, measured], dtype=np.float64)
    spike = columns("spike").astype(np.float64)
    exposure = assay["exposure"]
    variance = np.mean((spike / exposure - 1) ** 2 - spike / exposure ** 2)
    strength = 1 / np.clip(variance, .025, .24)
    eff = ((spike + strength) / (exposure + strength))[measured]

    # Canonicalize the lineage blocks so that all iterative fits, including
    # the initialization of the lot mixture, commute with block relabeling.
    lineage = np.lexsort(profile[::3, ::-1].T)
    states = (3 * lineage[:, None] + np.arange(3)).reshape(-1)
    field = Field(counts, assay["depth"].numpy(), assay["pairs"].numpy(), assay["paths"].numpy(),
                  columns("band")[measured], assay["tags"].numpy(), profile[states][:, measured],
                  columns("ambient")[measured], theta[measured], eff)
    ncart = len(field.pairs)
    labels = np.zeros(ncart, dtype=np.intp)
    log_multiplier = np.zeros((3, measured.sum()))
    field.fit_likelihood(labels, np.broadcast_to(eff, (3, len(eff))))
    field.iterate(8, learn_at=(1, 3, 5))

    if ncart >= 3:
        score, info = field.lot_sites(labels, log_multiplier)
        if np.any(info):
            membership = initial_lot_membership(score, info)
            for round_index in range(2):
                fitted, membership = fit_lots(score, info, membership, 9, 96)
                labels = membership.argmax(axis=1)
                log_multiplier = fitted if round_index == 0 else .28 * log_multiplier + .72 * fitted
                field.fit_likelihood(labels, eff * np.exp(log_multiplier))
                field.iterate(6, learn_at=(1, 3))
                if round_index == 0:
                    score, info = field.lot_sites(labels, log_multiplier)

    weights = field.posterior.sum(axis=3).reshape(-1, 15)[:, states.argsort()]
    fraction = field.posterior.sum(axis=(1, 2)) @ field.grid
    return np.ascontiguousarray(weights.clip(0, 1)), fraction.clip(0, 1)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('nnets.py')
s=p.read_bytes()
s=s.replace(b'        raise NotImplementedError("implement the inverse measurement model")',b'''        from panel import profiles
        from reconstruction import reconstruct

        order = genes.argsort()
        profile, theta = profiles(self, head, latent, genes[order])
        weights, fraction = reconstruct(
            profile.detach().numpy(), theta[0].detach().numpy(), assay, order.numpy()
        )
        return torch.from_numpy(weights), torch.from_numpy(fraction)''')
p.write_bytes(s)
PY
sed -i '/order = slots.reshape(-1)/a\    slot_lots = np.repeat(capture[0], pairs.shape[1] * 2)' reconstruction.py
sed -i 's/(capture\[0\] == lot)/(slot_lots == lot)/' reconstruction.py
python3 - <<'PY'
from pathlib import Path
p=Path('reconstruction.py')
s=p.read_text().replace('    partner = slots[:, ::-1].reshape(-1)\n    order = slots.reshape(-1)','    order = slots.reshape(-1)\n    partner = np.empty_like(order)\n    partner[order] = slots[:, ::-1].reshape(-1)',1)
p.write_text(s)
PY
cp reconstruction.py .previous_reconstruction
python3 - <<'PY'
from pathlib import Path
p=Path('reconstruction.py')
s=p.read_text()
beg=s.index('def fit_lots(')
end=s.index('\n\ndef reconstruct',beg)
s=s[:beg]+'''def fit_lots(score, info, membership, steps, measured, spike_precision):
    """Fit shared capture and three centered lot profiles to the local likelihood."""
    for step in range(steps):
        information = membership.T @ info
        precision = information + 8.
        target = membership.T @ score
        inverse = 1 / precision
        total_inverse = inverse.sum(axis=0)
        center = (target * inverse).sum(axis=0) / total_inverse
        slope_center = (information * inverse).sum(axis=0) / total_inverse
        profile = (target - center) * inverse
        slope = (information - slope_center) * inverse
        shared_score = (target - information * profile).sum(axis=0)
        shared_info = (information * (1 - slope)).sum(axis=0)
        shift = np.clip(shared_score / (shared_info + spike_precision), -.4, .4)
        profile -= slope * shift
        profile -= profile.sum(axis=1, keepdims=True) / (measured + 4.)
        profile = np.clip(profile, -1.25, 1.25)
        profile -= profile.mean(axis=0)
        capture = profile + shift
        objective = score @ capture.T - .5 * info @ (capture ** 2).T
        prior = (membership.sum(axis=0) + 2) / (len(membership) + 6)
        temperature = max(1.25, 2.6 - .22 * step)
        membership = softmax(objective / temperature + np.log(prior), axis=1)
    return capture, membership
'''+s[end:]
s=s.replace('    ncart = len(field.pairs)','    spike_precision = 2 * (spike[measured] + strength)\n    ncart = len(field.pairs)')
s=s.replace('            for round_index in range(2):\n                fitted, membership = fit_lots(score, info, membership, 9, 96)','''            rounds = 2
            round_index = 0
            while round_index < rounds:
                fitted, membership = fit_lots(score, info, membership, 9, 96, spike_precision)
                if round_index == 0 and np.std(fitted - fitted.mean(axis=0)) > .27:
                    rounds = 3''')
s=s.replace('                field.iterate(6, learn_at=(1, 3))\n                if round_index == 0:\n                    score, info = field.lot_sites(labels, log_multiplier)','''                field.iterate(6, learn_at=(1, 3))
                round_index += 1
                if round_index < rounds:
                    score, info = field.lot_sites(labels, log_multiplier)''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('reconstruction.py')
s=p.read_text().replace('        self.profile = profile\n        self.ambient = ambient\n','')
s=s.replace('    def iterate(self, steps, learn_at=()):\n        dims', '''    def iterate(self, steps, learn_at=()):
        # Pass the evidence from the other factors to each track. Excluding
        # the receiving track's own message avoids reinforcing its prior.
        dims''')
s=s.replace('    measured = columns("counts")[0] >= 0\n    counts = np.ascontiguousarray(columns("counts")[:, measured], dtype=np.float64)', '    recorded = columns("counts")\n    measured = recorded[0] >= 0\n    counts = np.ascontiguousarray(recorded[:, measured], dtype=np.float64)')
s=s.replace('    variance = np.mean((spike / exposure - 1) ** 2 - spike / exposure ** 2)\n    strength = 1 / np.clip(variance, .025, .24)', '''    variance = .08
    if exposure >= 1.:
        relative = spike / exposure
        variance = np.mean((relative - 1) ** 2 - relative / exposure)
    strength = 1 / np.clip(variance, .025, .24)''')
p.write_text(s)
for name in ('.check_reconstruction.py', '.debug.py', '.debug2.py', '.fit_debug.py',
             '.previous_reconstruction', '.variants.py', '.variants_no_lots.py'):
    Path(name).unlink(missing_ok=True)
PY
