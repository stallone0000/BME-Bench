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

def infer(panel, evidence):
    T, N = panel.valid.shape
    origin = np.full((T, N, 2), 0.5, dtype=np.float64)
    interval = np.zeros((T, N, 2), dtype=np.float64)

    # Naive per-child independent 2-state HMM ignoring flips, contrasts, tracts, repeats, offspring
    for s in range(2):
        for j in range(N):
            # Emission prob for state 0 (A/C -> marker==1) and state 1 (B/D -> marker==0)
            em = np.ones((T, 2), dtype=np.float64)
            for t in range(T):
                m = panel.marker[t, j, s]
                e = float(panel.error[t, j, s])
                if m == 1:
                    em[t, 0] = 1.0 - e
                    em[t, 1] = e
                elif m == 0:
                    em[t, 0] = e
                    em[t, 1] = 1.0 - e

            alpha = np.zeros((T, 2), dtype=np.float64)
            alpha[0] = 0.5 * em[0]
            alpha[0] /= alpha[0].sum()
            for t in range(1, T):
                sw = float(panel.switch[t, s])
                a0 = alpha[t - 1, 0] * (1.0 - sw) + alpha[t - 1, 1] * sw
                a1 = alpha[t - 1, 0] * sw + alpha[t - 1, 1] * (1.0 - sw)
                alpha[t, 0] = a0 * em[t, 0]
                alpha[t, 1] = a1 * em[t, 1]
                alpha[t] /= alpha[t].sum()

            beta = np.ones((T, 2), dtype=np.float64)
            for t in range(T - 2, -1, -1):
                sw = float(panel.switch[t + 1, s])
                b0 = (1.0 - sw) * em[t + 1, 0] * beta[t + 1, 0] + sw * em[t + 1, 1] * beta[t + 1, 1]
                b1 = sw * em[t + 1, 0] * beta[t + 1, 0] + (1.0 - sw) * em[t + 1, 1] * beta[t + 1, 1]
                beta[t, 0] = b0
                beta[t, 1] = b1
                beta[t] /= beta[t].sum()

            post = alpha * beta
            post /= post.sum(axis=1, keepdims=True)
            origin[:, j, s] = post[:, 0]

            for t in range(1, T):
                sw = float(panel.switch[t, s])
                p00 = alpha[t - 1, 0] * (1.0 - sw) * em[t, 0] * beta[t, 0]
                p01 = alpha[t - 1, 0] * sw * em[t, 1] * beta[t, 1]
                p10 = alpha[t - 1, 1] * sw * em[t, 0] * beta[t, 0]
                p11 = alpha[t - 1, 1] * (1.0 - sw) * em[t, 1] * beta[t, 1]
                tot = p00 + p01 + p10 + p11
                interval[t, j, s] = (p01 + p10) / tot if tot > 0 else 0.0

    # Naive event posterior using uniform pair weights and independent event prior
    step_w = np.array([0.06, 0.14, 0.30, 0.30, 0.14, 0.06])
    event = np.zeros((T, N, 13), dtype=np.float64)
    for t in range(T):
        r = float(panel.risk[t])
        fa = float(panel.father[t])
        prior = np.zeros(13, dtype=np.float64)
        prior[0] = 1.0 - r
        prior[1:7] = r * fa * step_w
        prior[7:13] = r * (1.0 - fa) * step_w
        log_pr = np.log(np.maximum(prior, 1e-300))
        for j in range(N):
            if not panel.valid[t, j]:
                event[t, j, 0] = 1.0
                continue
            # Average over 4 pairs using origin as proxy
            p_p0 = origin[t, j, 0]
            p_m0 = origin[t, j, 1]
            pw = np.array([p_p0 * p_m0, p_p0 * (1 - p_m0), (1 - p_p0) * p_m0, (1 - p_p0) * (1 - p_m0)])
            ll = evidence[t, j]  # (4, 13)
            log_joint = ll + log_pr[None, :] + np.log(np.maximum(pw, 1e-12))[:, None]
            m = np.max(log_joint)
            probs = np.exp(log_joint - m).sum(axis=0)
            probs /= probs.sum()
            event[t, j] = probs

    return origin, interval, event
