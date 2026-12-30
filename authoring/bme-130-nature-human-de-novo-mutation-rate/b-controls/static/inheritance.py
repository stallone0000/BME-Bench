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
STEPP = np.array([.06, .14, .30, .30, .14, .06])


def infer(panel, evidence):
    """Static control: priors only, no coupling or observation use."""
    T, N, _ = panel.marker.shape
    origin = np.full((T, N, 2), .5)
    interval = np.repeat(panel.switch[:, None, :], N, axis=1).astype(float)
    interval[0] = 0
    ev = np.zeros((T, N, 13))
    r, f = panel.risk[:, None], panel.father[:, None]
    ev[..., 1:7] = r[..., None] * f[..., None] * STEPP
    ev[..., 7:] = r[..., None] * (1 - f[..., None]) * STEPP
    ev[..., 0] = 1 - ev[..., 1:].sum(-1)
    ev[~panel.valid] = 0
    ev[~panel.valid, 0] = 1
    return origin, interval, ev
