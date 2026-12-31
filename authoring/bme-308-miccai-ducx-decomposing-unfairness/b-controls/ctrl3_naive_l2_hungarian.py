"""Control 3: Naive decoupled isotropic L2 image matching + Hungarian hard assignment."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def link(pilot, target):
    B, N = target["archive"].shape[:2]
    arch = target["archive"].reshape(B, N, -1).astype(np.float64)
    prev = target["preview"].reshape(B, N, -1).astype(np.float64)
    # Isotropic L2 distance (ignores correlated background, banding, quadrant noise, tabular cues, soft posteriors)
    scores = np.einsum("bid,bjd->bij", prev, arch)
    P = np.zeros((B, N, N), dtype=np.float64)
    for b in range(B):
        r, c = linear_sum_assignment(-scores[b])
        P[b, r, c] = 1.0
    return P


def run_single(target, weights):
    P = np.asarray(weights, dtype=np.float64)
    B, N = P.shape[:2]
    group = target["group"]
    answer = target["answer"]
    pred = target["prediction"]
    edges = target["edges"]
    words = target["words"]
    correct = (pred[:, :, None, :] == answer[:, None, :, :]).astype(np.float64)
    tool_used = (edges.sum(axis=-2) > 0).astype(np.float64)
    edges_f = edges.astype(np.float64)
    words_f = words.astype(np.float64)

    outcome = np.empty((B, 2), dtype=np.float64)
    exposure = np.empty((B, 2, 6), dtype=np.float64)
    routing = np.empty((B, 2, 7, 6), dtype=np.float64)
    language = np.empty((B, 2, 2), dtype=np.float64)

    for a in range(2):
        g1 = (group[:, :, a] == 1).astype(np.float64)
        g0 = (group[:, :, a] == 0).astype(np.float64)
        P1 = P * g1[:, None, :]
        P0 = P * g0[:, None, :]
        D1 = P1.sum(axis=(1, 2)) * 5.0
        D0 = P0.sum(axis=(1, 2)) * 5.0
        C1 = np.einsum("bij,bijq->b", P1, correct)
        C0 = np.einsum("bij,bijq->b", P0, correct)
        outcome[:, a] = np.abs(C1 / D1 - C0 / D0)

        cw1 = np.einsum("bij,bijq->biq", P1, correct)
        cw0 = np.einsum("bij,bijq->biq", P0, correct)
        w1 = P1.sum(axis=2)
        w0 = P0.sum(axis=2)
        Ce1 = np.einsum("biq,biqt->bt", cw1, tool_used)
        Ce0 = np.einsum("biq,biqt->bt", cw0, tool_used)
        De1 = np.einsum("bi,biqt->bt", w1, tool_used)
        De0 = np.einsum("bi,biqt->bt", w0, tool_used)
        exposure[:, a, :] = (Ce1 + 0.5) / (De1 + 1.0) - (Ce0 + 0.5) / (De0 + 1.0)

        e_study = edges_f.sum(axis=2)
        E1 = np.einsum("bi,bist->bst", w1, e_study)
        E0 = np.einsum("bi,bist->bst", w0, e_study)
        R1 = E1.sum(axis=-1, keepdims=True)
        R0 = E0.sum(axis=-1, keepdims=True)
        routing[:, a, :, :] = (E1 + 0.25) / (R1 + 1.5) - (E0 + 0.25) / (R0 + 1.5)

        w_study = words_f.sum(axis=2)
        S1 = np.einsum("bi,bik->bk", w1, w_study)
        S0 = np.einsum("bi,bik->bk", w0, w_study)
        language[:, a, :] = np.abs(S1 / D1[:, None] - S0 / D0[:, None])

    return dict(outcome=outcome, exposure=exposure, routing=routing, language=language)
