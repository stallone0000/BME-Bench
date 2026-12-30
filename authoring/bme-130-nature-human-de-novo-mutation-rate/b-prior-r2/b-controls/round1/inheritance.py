import itertools
import numpy as np

def convert_state(state, haplotype, all_states):
    if haplotype in ["B", "D", "hap2", "hap4"]:
        common_state = set(all_states) ^ set(state)
    else:
        common_state = state
    return common_state


def create_transition_matrix(states, stay_same_likelihood, change_punishment):
    num_states = len(states)
    transition_matrix = np.zeros([num_states, num_states])

    for i in range(num_states):
        for j in range(num_states):

            dissimilarity = len(set(states[i]) ^ set(states[j]))

            if dissimilarity == 0:
                likelihood = stay_same_likelihood
            else:
                likelihood = (stay_same_likelihood - change_punishment) ** dissimilarity

            transition_matrix[i][j] = likelihood

    return transition_matrix


def powerset(iterable):
    "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    s = list(iterable)
    return itertools.chain.from_iterable(
        itertools.combinations(s, r) for r in range(len(s) + 1)
    )


def marker_table(raw):
    """Encode sibling subsets and canonical A or C carriage."""
    T, N, _ = raw.alt.shape
    children = tuple(range(N))
    states = list(powerset(children))
    bits = np.array([[int(c in s) for c in children] for s in states])
    changes = -np.log2(create_transition_matrix(states, 1., .5)).astype(int)
    calls = raw.alt.copy()
    for t in range(T):
        for side in range(2):
            phase = "ABCD"[2*side + raw.phase[t, side]]
            present = np.flatnonzero(raw.alt[t,:,side] == 1)
            first = convert_state(present, phase, children)
            for c in children:
                if calls[t,c,side] >= 0:
                    calls[t,c,side] = int(c in first)
    return bits, changes, calls


# EDIT BELOW
from numba import njit


@njit(fastmath=True)
def _local_emissions(likelihood, mixture, configurations, markers):
    rows = likelihood.shape[0]
    states, children = configurations.shape
    repeat = np.zeros((rows, states))
    for t in range(rows):
        for bias in range(3):
            for orientation in range(4):
                weight = mixture[t, bias, orientation]
                if weight == 0:
                    continue
                for state in range(states):
                    value = weight
                    for c in range(children):
                        value *= likelihood[t, bias, c, configurations[state, c] ^ orientation]
                    repeat[t, state] += value
    emission = repeat * markers
    for t in range(rows):
        emission[t] /= emission[t].max()
    return repeat, emission


@njit(fastmath=True)
def _event_row(likelihood, weighted, mixture, configurations, local, repeat):
    states, children = configurations.shape
    pair_mass = np.zeros((3, children, 8))
    # Split each smoothed state mass across its shared assay bias and orientations.
    posterior_weight = np.zeros(states)
    for state in range(states):
        if repeat[state] > 0:
            posterior_weight[state] = local[state] / repeat[state]
    for bias in range(3):
        for orientation in range(4):
            weight = mixture[bias, orientation]
            if weight == 0:
                continue
            for state in range(states):
                if posterior_weight[state] == 0:
                    continue
                value = weight * posterior_weight[state]
                for c in range(children):
                    value *= likelihood[bias, c, configurations[state, c] ^ orientation]
                for c in range(children):
                    pair_mass[bias, c, configurations[state, c] ^ orientation] += value
    result = np.zeros((children, 13))
    for bias in range(3):
        for c in range(children):
            for configuration in range(8):
                total = likelihood[bias, c, configuration]
                if total > 0:
                    weight = pair_mass[bias, c, configuration] / total
                    for e in range(13):
                        result[c, e] += weight * weighted[bias, c, configuration, e]
    return result


def _phase_maps(panel):
    """Carry the phase at each open bridge's start until its right endpoint."""
    rows = len(panel.pos)
    active = np.zeros((rows + 1, 2), dtype=bool)
    starts = np.zeros((rows, 2), dtype=bool)
    for side in range(2):
        for end in np.flatnonzero(panel.bridge[:, side] >= 0):
            start = panel.bridge[end, side]
            active[start + 1:end + 1, side] = True
            starts[start, side] = True

    # At index t, the layout is that of row t-1. Each layout consists
    # of the two current phase bits followed by the active bridge bits.
    groups = 4 << active.sum(axis=1)
    destination = np.zeros((rows, 16), dtype=np.int64)
    weight = np.ones((rows, 16))
    for t in range(rows):
        old_sides = list(np.flatnonzero(active[t]))
        new_sides = list(np.flatnonzero(active[t + 1]))
        for group in range(groups[t]):
            phase = group & 3
            memory = {s: (group >> (2 + i)) & 1 for i, s in enumerate(old_sides)}
            destination[t, group] = phase
            for i, s in enumerate(new_sides):
                bit = (phase >> s) & 1 if starts[t, s] else memory[s]
                destination[t, group] |= bit << (2 + i)
            for s in range(2):
                bit = (phase >> s) & 1
                if panel.anchor[t, s] >= 0:
                    weight[t, group] *= 0.955 if panel.anchor[t, s] == bit else 0.045
                if panel.bridge[t, s] >= 0:
                    agrees = panel.parity[t, s] == (bit ^ memory[s])
                    weight[t, group] *= 0.988 if agrees else 0.012
    return groups, destination, weight


@njit(fastmath=True)
def _transition(source, target, stride, change):
    if change == 0:
        target[:] = source
        return
    stay = 1 - change
    for start in range(0, len(source), 2 * stride):
        for i in range(start, start + stride):
            j = i + stride
            a, b = source[i], source[j]
            target[i] = stay * a + change * b
            target[j] = change * a + stay * b


@njit(fastmath=True)
def _crossover_transition(source, target, left, stride, change):
    """Apply the adjoint transition and contract the edges that change."""
    if change == 0:
        target[:] = source
        return 0.
    stay = 1 - change
    changed = 0.
    for start in range(0, len(source), 2 * stride):
        for i in range(start, start + stride):
            j = i + stride
            a, b = source[i], source[j]
            changed += left[i] * b + left[j] * a
            target[i] = stay * a + change * b
            target[j] = change * a + stay * b
    return change * changed


@njit(fastmath=True)
def _smooth(emission, repeat, likelihood, weighted, mixture, configurations,
            groups, destinations, weights, changes, initial_phase, complement):
    rows, block = emission.shape
    children = configurations.shape[1]
    homolog_bits = 2 * children
    state_bits = homolog_bits + 4
    homolog_states = 1 << homolog_bits

    offsets = np.zeros(rows + 1, dtype=np.int64)
    for t in range(rows):
        offsets[t + 1] = offsets[t] + groups[t + 1] * block
    alpha = np.empty(offsets[-1])
    capacity = groups.max() * block
    scratch = np.empty((2, capacity))
    # Homolog transitions stay within a block for each relay and phase setting.
    homolog_scratch = np.empty((2, homolog_states))
    scale = np.empty(rows)
    for t in range(rows):
        count = groups[t] * block
        current = alpha[offsets[t]:offsets[t + 1]]
        current[:] = 0.
        source = scratch[0, :count]
        if t == 0:
            for phase in range(4):
                prob = 1.
                for side in range(2):
                    prob *= initial_phase[side] if (phase >> side) & 1 else 1 - initial_phase[side]
                source[phase * block:(phase + 1) * block] = prob / block
        else:
            previous = alpha[offsets[t - 1]:offsets[t]]
            for start in range(0, count, homolog_states):
                end = start + homolog_states
                part = previous[start:end]
                for bit in range(homolog_bits - 1):
                    target = homolog_scratch[bit % 2]
                    _transition(part, target, 1 << bit, changes[t, bit])
                    part = target
                _transition(part, source[start:end], 1 << (homolog_bits - 1),
                            changes[t, homolog_bits - 1])
            for bit in range(homolog_bits, state_bits):
                target = scratch[1 - bit % 2, :count]
                _transition(source, target, 1 << bit, changes[t, bit])
                source = target
        for group in range(groups[t]):
            destination = destinations[t, group] * block
            old = group * block
            for state in range(block):
                current[destination + state] += weights[t, group] * source[old + state]
        for group in range(groups[t + 1]):
            phase = group & 3
            for state in range(block):
                current[group * block + state] *= emission[t, state ^ complement[phase]]
        scale[t] = current.sum()
        current /= scale[t]

    origin = np.zeros((rows, 2, children))
    crossover = np.zeros_like(origin)
    events = np.empty((rows, children, 13))
    beta = np.ones(capacity)
    prefix = np.empty((homolog_bits, homolog_states))
    local = np.empty(block)
    canonical = np.empty(block)
    for t in range(rows - 1, -1, -1):
        current = alpha[offsets[t]:offsets[t + 1]]
        local[:] = 0.
        canonical[:] = 0.
        for group in range(groups[t + 1]):
            phase = group & 3
            for state in range(block):
                index = group * block + state
                mass = current[index] * beta[index]
                local[state ^ complement[phase]] += mass
                canonical[state] += mass
        norm = canonical.sum()
        for bit in range(homolog_bits):
            stride = 1 << bit
            mass = 0.
            for start in range(stride, block, 2 * stride):
                for state in range(start, start + stride):
                    mass += canonical[state]
            origin[t, bit // children, bit % children] = mass / norm
        events[t] = _event_row(likelihood[t], weighted[t], mixture[t],
                               configurations, local / norm, repeat[t])
        if t == 0:
            break

        count = groups[t] * block
        source = scratch[0, :count]
        for group in range(groups[t]):
            phase = group & 3
            destination = destinations[t, group] * block
            inv = weights[t, group] / scale[t]
            for state in range(block):
                source[group * block + state] = (
                    beta[destination + state] * inv * emission[t, state ^ complement[phase]])
        step = 1
        for bit in range(state_bits - 1, homolog_bits - 1, -1):
            target = scratch[step, :count]
            _transition(source, target, 1 << bit, changes[t, bit])
            source = target
            step = 1 - step

        # The prefix contains earlier axes of this transition applied to the
        # previous forward message. The adjoint contains all later axes.
        previous = alpha[offsets[t - 1]:offsets[t]]
        for start in range(0, count, homolog_states):
            end = start + homolog_states
            prefix[0] = previous[start:end]
            for bit in range(homolog_bits - 1):
                _transition(prefix[bit], prefix[bit + 1], 1 << bit, changes[t, bit])
            part = source[start:end]
            for bit in range(homolog_bits - 1, -1, -1):
                target = beta[start:end] if bit == 0 else homolog_scratch[bit % 2]
                changed = _crossover_transition(part, target, prefix[bit],
                                                 1 << bit, changes[t, bit])
                crossover[t, bit // children, bit % children] += changed
                part = target
        crossover[t] /= norm
    return origin, crossover, events


def infer(panel, evidence):
    """Smooth the joint chromosome state and decode canonical transmissions."""
    rows, children, _ = panel.marker.shape
    subsets = 1 << children
    block = 4 * subsets**2
    # Low to high bits within a block: paternal, maternal, then offspring relay.
    state = np.arange(block)
    child_bits = 1 << np.arange(children)
    father_first = (state[:, None] & child_bits) != 0
    mother_first = (state[:, None] & (child_bits << children)) != 0
    configurations = 2 * (~father_first) + (~mother_first)
    for k, child in enumerate(panel.tracked):
        configurations[:, child] += 4 * ((state >> (2 * children + k)) & 1)

    subset_order = np.argsort(panel.bits @ child_bits)
    membership = panel.bits[subset_order].astype(bool)
    allowed = panel.marker[:, None, :, :] == membership[None, :, :, None]
    marker_prob = np.where(allowed, 1 - panel.error[:, None], panel.error[:, None])
    marker_prob = np.where(panel.marker[:, None] < 0, 1., marker_prob).prod(axis=2)
    markers = marker_prob[:, state % subsets, 0] * marker_prob[:, (state // subsets) % subsets, 1]

    orientation = panel.orient
    orientation_mass = np.stack((orientation, 1 - orientation), axis=-1)
    orientation_mass = (orientation_mass[:, 0, :, None] * orientation_mass[:, 1, None, :])
    bias_mass = np.column_stack((panel.slip / 2, 1 - panel.slip, panel.slip / 2))
    mixture = bias_mass[..., None] * orientation_mass.reshape(rows, 1, 4)

    likelihood, weighted = evidence
    repeat, emission = _local_emissions(likelihood, mixture, configurations, markers)
    changes = np.column_stack((np.repeat(panel.switch, children, axis=1),
                               panel.relay, panel.flip))
    complement = (subsets - 1) * np.array([0, 1, subsets, subsets + 1])
    origin, interval, event = _smooth(
        emission, repeat, likelihood, weighted, mixture, configurations,
        *_phase_maps(panel), changes, panel.flip[0], complement)

    origin = np.clip(origin.transpose(0, 2, 1), 0, 1)
    interval = interval.transpose(0, 2, 1)
    np.clip(interval[1:], np.abs(np.diff(origin, axis=0)),
            1 - np.abs(origin[:-1] + origin[1:] - 1), out=interval[1:])
    event /= event.sum(axis=-1, keepdims=True)
    event[~panel.valid] = 0.
    event[~panel.valid, 0] = 1.
    return origin, interval, event
