"""Control 5: Strong competent stationary-EM baseline (6400-study pooled EM + Sinkhorn, ignores non-stationary quadrant/reliability drift)."""
import numpy as np


from scipy.special import logsumexp


def _sinkhorn(logW, max_iters=400, tol=1e-10):
    L = np.clip(logW - logW.max(axis=2, keepdims=True), -60.0, 0.0)
    for it in range(max_iters):
        L -= logsumexp(L, axis=2, keepdims=True)
        L -= logsumexp(L, axis=1, keepdims=True)
        if it % 20 == 19:
            P = np.exp(L)
            if max(float(np.max(np.abs(P.sum(axis=2) - 1.0))), float(np.max(np.abs(P.sum(axis=1) - 1.0)))) < tol:
                return P
    return np.exp(L)


def link(pilot, target):
    B, N = target["archive"].shape[:2]
    if B == 1 and N == 2:
        return np.eye(N, dtype=np.float64)[None, :, :]

    R_p = (pilot["preview"] - pilot["archive"]).reshape(-1, 400).astype(np.float64)
    arch_t = target["archive"].reshape(B, N, 400).astype(np.float64)
    prev_t = target["preview"].reshape(B, N, 400).astype(np.float64)

    S_cur = (R_p.T @ R_p) / max(len(R_p), 1)
    S_cur = 0.85 * S_cur + 0.15 * max(np.trace(S_cur) / 400.0, 1e-3) * np.eye(400)

    p_acc = np.clip(float(np.mean(pilot["prediction"] == pilot["answer"])), 0.18, 0.98)
    match = (target["prediction"][:, :, None, :] == target["answer"][:, None, :, :])
    tg_code = target["group"][:, :, 0] * 2 + target["group"][:, :, 1]
    te = target["edges"].sum(axis=2).astype(np.float64)
    tw = target["words"].sum(axis=2).astype(np.float64)

    pg_code = (pilot["group"][:, :, 0] * 2 + pilot["group"][:, :, 1]).ravel()
    pe = pilot["edges"].sum(axis=2).reshape(-1, 7, 6).astype(np.float64)
    pw = pilot["words"].sum(axis=2).reshape(-1, 2).astype(np.float64)
    log_pe = np.zeros((4, 7, 6))
    lam_w = np.zeros((4, 2))
    for k in range(4):
        m = (pg_code == k)
        cnt = pe[m].sum(axis=0) + 1.0
        log_pe[k] = np.log(cnt / cnt.sum(axis=1, keepdims=True))
        lam_w[k] = np.maximum(pw[m].mean(axis=0) if np.any(m) else 0.1, 0.05)

    for it in range(3):
        Prec = np.linalg.inv(S_cur)
        logW = np.einsum("bid,bjd->bij", prev_t @ Prec, arch_t)
        logW += np.where(match, np.log(6.0 * p_acc), np.log(1.2 * (1.0 - p_acc))).sum(axis=-1)
        ll_gw = (
            np.einsum("bist,cst->bic", te, log_pe)
            + np.einsum("bik,ck->bic", tw, np.log(lam_w))
            - lam_w.sum(axis=1)[None, None, :]
        )
        logW += ll_gw[np.arange(B)[:, None, None], np.arange(N)[None, :, None], tg_code[:, None, :]]
        P = _sinkhorn(logW)

        if it < 2:
            p_acc = np.clip(float(np.einsum("bij,bijq->", P, match.astype(np.float64)) / (B * N * 5.0)), 0.18, 0.97)
            P_arch = np.einsum("bij,bjd->bid", P, arch_t)
            S_t = (
                np.einsum("bid,bie->de", prev_t, prev_t)
                + np.einsum("bjd,bje->de", arch_t, arch_t)
                - np.einsum("bid,bie->de", prev_t, P_arch)
                - np.einsum("bid,bie->de", P_arch, prev_t)
            )
            S_cur = (R_p.T @ R_p + S_t) / (len(R_p) + B * N) + 1e-3 * np.eye(400)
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
