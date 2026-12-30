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
def _marker_likelihood(panel):
    reported = panel.marker[:, None]
    match = panel.bits[None, :, :, None] == reported
    error = panel.error[:, None]
    forward = np.where(reported < 0, 1, np.where(match, 1 - error, error))
    reversed_phase = np.where(reported < 0, 1, np.where(match, error, 1 - error))
    flip = panel.flip[:, None]
    side = (1 - flip) * forward.prod(axis=2) + flip * reversed_phase.prod(axis=2)
    return side[:, :, 0, None] * side[:, None, :, 1]


def _mix_orientations(values, complement, orient):
    """Average a joint state table over the two shared length orientations."""
    paternal, maternal = orient
    values = paternal * values + (1 - paternal) * values[complement, :]
    return maternal * values + (1 - maternal) * values[:, complement]


def infer(panel, evidence):
    """Return arrays of origin, interval and repeat probabilities."""
    repeat_likelihood, repeat_classes = evidence
    rows, children = panel.valid.shape
    bits = panel.bits
    states = len(bits)
    complement = np.argmax(panel.changes, axis=1)

    # Index the inherited listed alleles under the reported length orientation.
    second = 1 - bits.T
    pair = 2 * second[:, :, None] + second[:, None, :]
    pair_flat = pair.reshape(children, -1)
    bias_prior = np.stack((panel.slip / 2, 1 - panel.slip, panel.slip / 2), axis=1)
    by_bias = np.empty((rows, states, states, 3))
    repeat = np.empty((rows, states, states))
    for t in range(rows):
        by_bias[t] = bias_prior[t]
        for child in range(children):
            by_bias[t] *= repeat_likelihood[t, child, pair[child]]
        repeat[t] = _mix_orientations(by_bias[t].sum(axis=-1), complement, panel.orient[t])

    marker = _marker_likelihood(panel)
    emission = marker * repeat
    emission /= emission.max(axis=(1, 2), keepdims=True)
    switch = panel.switch[:, :, None, None]
    changes = panel.changes[None, None]
    transition = switch**changes * (1 - switch)**(children - changes)

    prediction = np.empty_like(emission)
    filtered = np.empty_like(emission)
    prediction[0] = 1 / states**2
    for t in range(rows):
        filtered[t] = prediction[t] * emission[t]
        filtered[t] /= filtered[t].sum()
        if t + 1 < rows:
            paternal, maternal = transition[t + 1]
            prediction[t + 1] = paternal.T @ filtered[t] @ maternal

    origin = np.empty((rows, children, 2))
    interval = np.zeros_like(origin)
    event = np.zeros((rows, children, 13))
    event[..., 0] = 1
    differs = (bits[:, None, :] != bits[None, :, :]).reshape(states**2, children)
    differs = differs.astype(float)
    backward = np.ones((states, states))
    for t in range(rows - 1, -1, -1):
        posterior = filtered[t] * backward
        posterior /= posterior.sum()
        origin[t, :, 0] = posterior.sum(axis=1) @ bits
        origin[t, :, 1] = posterior.sum(axis=0) @ bits

        # The orientation averaging is symmetric, so it also maps the cavity
        # weights from homolog states back to listed-allele configurations.
        if panel.valid[t].any():
            cavity = prediction[t] * backward * marker[t]
            listed = _mix_orientations(cavity, complement, panel.orient[t])
            weights = listed[:, :, None] * by_bias[t]
            weights /= weights.sum()
            bias_weights = weights.reshape(-1, 3).T.copy()
            for child in np.flatnonzero(panel.valid[t]):
                pair_bias = np.stack([
                    np.bincount(pair_flat[child], weights=w, minlength=4)
                    for w in bias_weights
                ], axis=1)
                event[t, child] = np.einsum('pb,pbe->e', pair_bias, repeat_classes[t, child])
                event[t, child] /= event[t, child].sum()

        if t > 0:
            paternal, maternal = transition[t]
            following = emission[t] * backward
            previous = filtered[t - 1]
            paternal_future = paternal @ following

            # Sum over the other parent's states before forming each side's
            # joint distribution of homolog states across the interval.
            paternal_edges = paternal * ((previous @ maternal) @ following.T)
            maternal_edges = maternal * (previous.T @ paternal_future)
            interval[t, :, 0] = paternal_edges.ravel() @ differs / paternal_edges.sum()
            interval[t, :, 1] = maternal_edges.ravel() @ differs / maternal_edges.sum()
            backward = paternal_future @ maternal.T
            backward /= backward.max()

    return tuple(np.clip(values, 0, 1) for values in (origin, interval, event))
