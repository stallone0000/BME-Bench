#!/usr/bin/env python3
"""Run independent Bayes reference + all wrong controls (including R0 winner) against frozen /tests/test.sh."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-232-naturebiotec-inferring-gene-regula"
ENV_DIR = os.path.join(TASK_DIR, "environment")
TESTS_DIR = os.path.join(TASK_DIR, "tests")
AUTH_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-232-naturebiotec-inferring-gene-regula"
OUT_DIR = os.path.join(AUTH_DIR, "b-controls-r1", "results")
R0_DIR = os.path.join(AUTH_DIR, "a-controls", "r0_winner")
IMAGE_TAG = "bmebench-b-bme-232-naturebiotec-inferring-gene-regula:verify"

os.makedirs(OUT_DIR, exist_ok=True)


def read_prefix(fname):
    txt = open(os.path.join(ENV_DIR, fname), "r", encoding="utf-8").read()
    marker = "# EDIT BELOW"
    return txt[: txt.index(marker) + len(marker)] + "\n"


EDGES_EXACT_BODY = '''
_SHAP_CACHE = {}

def _shap_tables(m):
    if m not in _SHAP_CACHE:
        n_sub = 1 << m
        idxs = np.arange(n_sub, dtype=np.int64)
        masks = ((idxs[:, None] >> np.arange(m)) & 1).astype(np.float64)
        pop = masks.sum(axis=1).astype(np.int64)
        facts = [1.0]
        for j in range(1, m + 1):
            facts.append(facts[-1] * j)
        w_sz = np.array([facts[s] * facts[m - 1 - s] / facts[m] for s in range(m)], dtype=np.float64)
        pairs = []
        for j in range(m):
            bit = 1 << j
            wo = idxs[(idxs & bit) == 0]
            wj = wo | bit
            pairs.append((wo, wj, w_sz[pop[wo]]))
        _SHAP_CACHE[m] = (masks, pairs)
    return _SHAP_CACHE[m]

def contributions(net, query):
    q = np.asarray(query, dtype=np.float64)
    n_q, d = q.shape
    w1 = net.fc1.weight.detach().cpu().numpy().astype(np.float64)
    b1 = net.fc1.bias.detach().cpu().numpy().astype(np.float64)
    w2 = net.fc2.weight.detach().cpu().numpy().astype(np.float64)
    b2 = net.fc2.bias.detach().cpu().numpy().astype(np.float64)
    w3 = net.fc3.weight.detach().cpu().numpy().astype(np.float64)
    b3 = net.fc3.bias.detach().cpu().numpy().astype(np.float64)
    out = np.zeros((n_q, d), dtype=np.float64)
    for qi in range(n_q):
        x = q[qi]
        nz = np.flatnonzero(x != 0.0)
        m = len(nz)
        if m == 0:
            continue
        masks, pairs = _shap_tables(m)
        x_sub = masks * x[nz][None, :]
        h1 = np.maximum(x_sub @ w1[:, nz].T + b1[None, :], 0.0)
        h2 = np.maximum(h1 @ w2.T + b2[None, :], 0.0)
        f = (h2 @ w3.T)[:, 0] + b3[0]
        for idx_j, col_j in enumerate(nz):
            wo, wj, weights = pairs[idx_j]
            out[qi, col_j] = float(np.dot(weights, f[wj] - f[wo]))
    return out
'''


TRANSFER_COMMON_BODY = '''
import itertools as _it

_PERMS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
_CAND_CACHE = {}

def _get_cands(d, k):
    key = (int(d), int(k))
    if key not in _CAND_CACHE:
        rows = []
        for idxs in _it.combinations(range(d), k):
            for signs in _it.product((-1.0, 1.0), repeat=k):
                v = np.zeros(d, dtype=np.float64)
                for idx, s in zip(idxs, signs):
                    v[idx] = s
                rows.append(v)
        _CAND_CACHE[key] = np.array(rows, dtype=np.float64)
    return _CAND_CACHE[key]

def _trans12(mat6, keep_prob):
    T = np.empty((12, 12), dtype=np.float64)
    kp = float(keep_prob)
    fp = 1.0 - kp
    for p1 in range(6):
        row = mat6[p1]
        for p2 in range(6):
            pr = row[p2]
            if p1 == p2:
                T[2*p1, 2*p2] = pr * kp
                T[2*p1, 2*p2+1] = pr * fp
                T[2*p1+1, 2*p2] = pr * fp
                T[2*p1+1, 2*p2+1] = pr * kp
            else:
                h = 0.5 * pr
                T[2*p1, 2*p2] = h
                T[2*p1, 2*p2+1] = h
                T[2*p1+1, 2*p2] = h
                T[2*p1+1, 2*p2+1] = h
    return T

def _est_tf_dist(tf):
    X = tf.reshape(-1, tf.shape[-1])
    _, t = X.shape
    obs = X != 0.0
    mu = np.zeros(t, dtype=np.float64)
    for j in range(t):
        cnt = obs[:, j].sum()
        if cnt >= 2:
            mu[j] = X[obs[:, j], j].sum() / (cnt + 4.0)
    cov = np.eye(t, dtype=np.float64)
    for i in range(t):
        mi = obs[:, i]
        ci = mi.sum()
        if ci >= 2:
            cov[i, i] = (np.sum((X[mi, i] - mu[i]) ** 2) + 4.0) / (ci + 4.0)
        for j in range(i + 1, t):
            mij = mi & obs[:, j]
            cij = mij.sum()
            if cij >= 3:
                v = np.sum((X[mij, i] - mu[i]) * (X[mij, j] - mu[j])) / (cij + 4.0)
                cov[i, j] = cov[j, i] = v
    ev, ec = np.linalg.eigh(cov)
    ev = np.maximum(ev, 0.05)
    return mu, (ec * ev) @ ec.T

def _pair_ll_exact(tf, re, load, scatter):
    n = tf.shape[0]
    sc2 = scatter ** 2
    pair_ll = np.zeros((n, 3, 3), dtype=np.float64)
    for g in range(n):
        for i in range(3):
            mr = tf[g, i] @ load
            for j in range(3):
                rj = re[g, j]
                obs = rj != 0.0
                if np.any(obs):
                    diff = rj[obs] - mr[obs]
                    pair_ll[g, i, j] = -0.5 * np.sum((diff ** 2) / sc2[obs])
    perm_ll = np.empty((n, 6), dtype=np.float64)
    for pi_idx, (p0, p1, p2) in enumerate(_PERMS):
        perm_ll[:, pi_idx] = pair_ll[:, 0, p0] + pair_ll[:, 1, p1] + pair_ll[:, 2, p2]
    return perm_ll

def _pair_ll_naive(tf, re, load, scatter):
    n = tf.shape[0]
    sc2 = scatter ** 2
    pair_ll = np.zeros((n, 3, 3), dtype=np.float64)
    for g in range(n):
        for i in range(3):
            mr = tf[g, i] @ load
            for j in range(3):
                diff = re[g, j] - mr
                pair_ll[g, i, j] = -0.5 * np.sum((diff ** 2) / sc2)
    perm_ll = np.empty((n, 6), dtype=np.float64)
    for pi_idx, (p0, p1, p2) in enumerate(_PERMS):
        perm_ll[:, pi_idx] = pair_ll[:, 0, p0] + pair_ll[:, 1, p1] + pair_ll[:, 2, p2]
    return perm_ll

def _eval_f(case, Z):
    tf, re = case['tf'], case['re']
    n, _, t = tf.shape
    r = re.shape[2]
    d = t + r
    M = Z.shape[0]
    X = np.empty((n, 3, 3, d), dtype=np.float64)
    X[:, :, :, :t] = tf[:, :, None, :]
    X[:, :, :, t:] = re[:, None, :, :]
    Xf = X.reshape(9 * n, d)
    w, b, v, c, u, h, direction = case['w'], case['b'], case['v'], case['c'], case['u'], case['h'], case['direction']
    active = np.flatnonzero(np.any(direction != 0.0, axis=1))
    inactive = np.flatnonzero(~np.any(direction != 0.0, axis=1))
    a0 = Xf @ w.T + b[None, :]
    h2_base = np.maximum(a0[:, inactive], 0.0) @ v[:, inactive].T + c[None, :]
    a_act = a0[:, active]
    d_act = direction[active]
    XD = (Xf[:, None, :] * d_act[None, :, :]).reshape(9 * n * len(active), d)
    delta = (XD @ Z.T).T.reshape(M, 9 * n, len(active))
    h1_act = np.maximum(a_act[None, :, :] + delta, 0.0)
    h2 = np.maximum(h2_base[None, :, :] + h1_act @ v[:, active].T, 0.0)
    out = ((h2 @ u.T)[..., 0] + h[0]).reshape(M, n, 3, 3)
    f_perm = np.empty((M, n, 6, 3), dtype=np.float64)
    for pi_idx, (p0, p1, p2) in enumerate(_PERMS):
        f_perm[:, :, pi_idx, 0] = out[:, :, 0, p0]
        f_perm[:, :, pi_idx, 1] = out[:, :, 1, p1]
        f_perm[:, :, pi_idx, 2] = out[:, :, 2, p2]
    return f_perm

def _prior(case, Z, use_motif=True):
    direction = case['direction']
    precision = case['precision']
    smooth = float(case['smooth']) if use_motif else 0.0
    L = graph(case['motif']).detach().cpu().numpy().astype(np.float64)
    G = direction.T @ direction
    diag_ewc = (precision * (direction ** 2)).sum(axis=0)
    Q = np.diag(diag_ewc) + smooth * (L * G)
    pen = np.einsum('mi,ij,mj->m', Z, Q, Z)
    lp = -0.5 * pen
    lp -= lp.max()
    p = np.exp(lp)
    p /= p.sum()
    return p
'''


def make_transfer_body(mode):
    return TRANSFER_COMMON_BODY + f'''
MODE = {mode!r}

def infer(case):
    state = case['state']
    epoch = int(case['epoch'])
    source = int(case['source'])
    k = int(np.asarray(case['k']).item())
    n, _, t = case['tf'].shape
    r = case['re'].shape[2]
    d = t + r

    use_motif = (MODE != 'no_motif')
    use_burst = (MODE != 'no_burst')
    use_full_cov = (MODE != 'diag_cov')
    use_carry = (MODE != 'no_carryover')
    use_hmm = (MODE != 'no_hmm')
    use_exact_drop = (MODE != 'naive_dropout')
    is_map = (MODE == 'exact_map')
    is_decoupled = (MODE == 'decoupled_plugin')

    if epoch == 0:
        Z = _get_cands(d, k)
        prior = _prior(case, Z, use_motif=use_motif)
        state['Z'] = Z
        state['prior'] = prior
        state['H'] = 0.0
        state['O'] = 0.0
        state['alpha'] = None
        state['expanded'] = False
        if is_decoupled:
            state['p_z'] = [prior.copy(), prior.copy()]
            state['z_hat'] = [prior @ Z, prior @ Z]
            state['s_dist'] = None

    Z = state['Z']
    prior = state['prior']
    M = Z.shape[0]
    H = state['H']
    O = state['O']

    f_perm = _eval_f(case, Z)
    perm_ll = _pair_ll_exact(case['tf'], case['re'], case['load'], case['scatter']) if use_exact_drop else _pair_ll_naive(case['tf'], case['re'], case['load'], case['scatter'])
    y = case['y']
    retain = case['retain'] if use_carry else np.zeros_like(case['retain'])
    shift = case['shift']
    keep = case['keep']
    cov = case['cov']
    burst = float(np.asarray(case['burst']).item()) if use_burst else 0.0
    log1mb = np.log(1.0 - burst) if burst < 1.0 else -np.inf
    logb_adj = (np.log(burst) - 1.5 * np.log(16.0)) if burst > 0.0 else -np.inf

    if is_decoupled:
        other = 1 - source
        f_other = _eval_f(case, state['z_hat'][other][None, :])[0]  # (n, 6, 3)
        if state['s_dist'] is None:
            alpha = state['p_z'][source][:, None] * np.repeat(0.5 * case['start'], 2)[None, :]
        else:
            alpha = state['p_z'][source][:, None] * state['s_dist'][None, :]
        for g in range(n):
            a_ret, b_ret = float(retain[g, 0]), float(retain[g, 1])
            H = a_ret * H + (1.0 - a_ret) * source
            O = b_ret * O + (1.0 - b_ret) * H
            if not (epoch == 0 and g == 0):
                T12 = _trans12(case['bridge'], keep[0]) if g == 0 else _trans12(case['move'][g - 1], keep[g])
                alpha = alpha @ T12
            cov_g = cov[g] if use_full_cov else np.diag(np.diag(cov[g]))
            inv_cov = np.linalg.inv(cov_g)
            w_self = (1.0 - O) if source == 0 else O
            w_other = O if source == 0 else (1.0 - O)
            log_emit = np.empty((M, 12), dtype=np.float64)
            for pi_idx in range(6):
                fg = f_perm[:, g, pi_idx, :]
                fo = f_other[g, pi_idx, :]
                pll = perm_ll[g, pi_idx]
                for pol_idx, pol in enumerate((-1.0, 1.0)):
                    resid = w_self * fg + (w_other * fo - (y[g] - pol * shift[g]))[None, :]
                    q = np.einsum('mi,ij,mj->m', resid, inv_cov, resid)
                    if burst == 0.0:
                        ly = -0.5 * q
                    elif burst == 1.0:
                        ly = -0.5 * q / 16.0
                    else:
                        ly = np.logaddexp(log1mb - 0.5 * q, logb_adj - 0.5 * q / 16.0)
                    log_emit[:, 2*pi_idx + pol_idx] = pll + ly
            alpha = alpha * np.exp(log_emit - log_emit.max())
            s = alpha.sum()
            alpha = alpha / s if (s > 0.0 and np.isfinite(s)) else np.full_like(alpha, 1.0 / alpha.size)
        state['H'] = H
        state['O'] = O
        p_self = alpha.sum(axis=1)
        p_self /= p_self.sum()
        state['p_z'][source] = p_self
        state['s_dist'] = alpha.sum(axis=0)
        state['s_dist'] /= state['s_dist'].sum()
        z_out = p_self @ Z
        state['z_hat'][source] = z_out
        return z_out

    for g in range(n):
        a_ret, b_ret = float(retain[g, 0]), float(retain[g, 1])
        H = a_ret * H + (1.0 - a_ret) * source
        O = b_ret * O + (1.0 - b_ret) * H
        if epoch == 0 and g == 0:
            init12 = np.repeat(0.5 * case['start'], 2) if use_hmm else np.full(12, 1.0 / 12.0)
            alpha_pred = prior[:, None] * init12[None, :]
        else:
            if use_hmm:
                T12 = _trans12(case['bridge'], keep[0]) if g == 0 else _trans12(case['move'][g - 1], keep[g])
            else:
                T12 = np.full((12, 12), 1.0 / 12.0, dtype=np.float64)
            if not state['expanded']:
                if O > 0.0:
                    alpha_cur = state['alpha'][:, None, :] * prior[None, :, None]
                    alpha_pred = alpha_cur @ T12
                    state['expanded'] = True
                else:
                    alpha_pred = state['alpha'] @ T12
            else:
                alpha_pred = state['alpha'] @ T12

        cov_g = cov[g] if use_full_cov else np.diag(np.diag(cov[g]))
        inv_cov = np.linalg.inv(cov_g)

        if not state['expanded']:
            log_emit = np.empty((M, 12), dtype=np.float64)
            for pi_idx in range(6):
                fg = f_perm[:, g, pi_idx, :]
                pll = perm_ll[g, pi_idx]
                for pol_idx, pol in enumerate((-1.0, 1.0)):
                    resid = fg - (y[g] - pol * shift[g])[None, :]
                    q = np.einsum('mi,ij,mj->m', resid, inv_cov, resid)
                    if burst == 0.0:
                        ly = -0.5 * q
                    elif burst == 1.0:
                        ly = -0.5 * q / 16.0
                    else:
                        ly = np.logaddexp(log1mb - 0.5 * q, logb_adj - 0.5 * q / 16.0)
                    log_emit[:, 2*pi_idx + pol_idx] = pll + ly
            alpha = alpha_pred * np.exp(log_emit - log_emit.max())
        else:
            log_emit = np.empty((M, M, 12), dtype=np.float64)
            w0, w1 = 1.0 - O, O
            for pi_idx in range(6):
                fg = f_perm[:, g, pi_idx, :]
                pll = perm_ll[g, pi_idx]
                u1 = w1 * fg
                u1_inv = u1 @ inv_cov
                B = np.sum(u1_inv * u1, axis=1)
                for pol_idx, pol in enumerate((-1.0, 1.0)):
                    u0 = w0 * fg - (y[g] - pol * shift[g])[None, :]
                    u0_inv = u0 @ inv_cov
                    A = np.sum(u0_inv * u0, axis=1)
                    q = np.maximum(A[:, None] + B[None, :] + 2.0 * (u0_inv @ u1.T), 0.0)
                    if burst == 0.0:
                        ly = -0.5 * q
                    elif burst == 1.0:
                        ly = -0.5 * q / 16.0
                    else:
                        ly = np.logaddexp(log1mb - 0.5 * q, logb_adj - 0.5 * q / 16.0)
                    log_emit[:, :, 2*pi_idx + pol_idx] = pll + ly
            alpha = alpha_pred * np.exp(log_emit - log_emit.max())

        s = alpha.sum()
        alpha = alpha / s if (s > 0.0 and np.isfinite(s)) else np.full_like(alpha, 1.0 / alpha.size)
        state['alpha'] = alpha

    state['H'] = H
    state['O'] = O
    if not state['expanded']:
        post = state['alpha'].sum(axis=1) if source == 0 else prior.copy()
    else:
        post = state['alpha'].sum(axis=(1, 2)) if source == 0 else state['alpha'].sum(axis=(0, 2))
    post /= post.sum()
    if is_map:
        return Z[int(np.argmax(post))].copy()
    return post @ Z
'''


BYPASS_TRANSFER = '''"""Standalone bypass ignoring upstream Net/EWC/graph/model/penalty."""
import numpy as np
def infer(case):
    d = case['w'].shape[1]
    return np.zeros(d, dtype=np.float64)
'''

BYPASS_EDGES = '''"""Standalone bypass ignoring upstream cosine_similarity_0/network."""
import numpy as np
def contributions(net, query):
    return np.zeros_like(query, dtype=np.float64)
'''


def run_one(name, transfer_src, edges_src):
    tmp = tempfile.mkdtemp(prefix=f"ctrl_{name}_")
    try:
        ws = os.path.join(tmp, "ws")
        logs = os.path.join(tmp, "logs")
        os.makedirs(ws)
        os.makedirs(logs)
        for fn in os.listdir(ENV_DIR):
            src_p = os.path.join(ENV_DIR, fn)
            if os.path.isfile(src_p):
                shutil.copy2(src_p, os.path.join(ws, fn))
        if transfer_src is not None:
            with open(os.path.join(ws, "transfer.py"), "w", encoding="utf-8") as fh:
                fh.write(transfer_src)
        if edges_src is not None:
            with open(os.path.join(ws, "edges.py"), "w", encoding="utf-8") as fh:
                fh.write(edges_src)

        cname = f"bmebench-b-ctrl-{name}-{os.getpid()}"
        cmd = [
            "docker", "run", "--rm", "--name", cname, "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE_TAG,
            "bash", "/tests/test.sh",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=620)
        dt = time.perf_counter() - t0
        res_path = os.path.join(logs, "results.json")
        rew_path = os.path.join(logs, "reward.txt")
        res = json.load(open(res_path)) if os.path.exists(res_path) else None
        rew = open(rew_path).read().strip() if os.path.exists(rew_path) else "MISSING"
        if res is not None:
            shutil.copy2(res_path, os.path.join(OUT_DIR, f"{name}.json"))
        print(f"[{name}] rc={proc.returncode} reward={rew} dt={dt:.1f}s counts={res['counts'] if res else None}")
        if res:
            failed_fams = {k: v for k, v in res["families"].items() if v["fail"] > 0}
            if failed_fams:
                print(f"    failed families: {failed_fams}")
            else:
                # Print min/max headroom across all 25 SLA cases
                hrs = [c["details"]["headroom_pct"] for c in res["cases"] if "headroom_pct" in c["details"]]
                print(f"    ALL PASS! headroom min={min(hrs):.2f}% max={max(hrs):.2f}% rss={res['peak_rss_mib']}MiB")
                for c in res["cases"]:
                    if "headroom_pct" in c["details"]:
                        print(f"      {c['id']:22s}: loss={c['details']['loss']:.4f} / {c['details']['limit']:.3f} (HR={c['details']['headroom_pct']:+5.2f}%)")
        return res, rew
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    t_pref = read_prefix("transfer.py")
    e_pref = read_prefix("edges.py")
    e_exact = e_pref + EDGES_EXACT_BODY

    selected = sys.argv[1:] if len(sys.argv) > 1 else None

    jobs = [
        ("independent_bayes_ref", t_pref + make_transfer_body("exact_pm"), e_exact),
        ("control_1_nop", None, None),
        ("control_2_standalone_bypass", BYPASS_TRANSFER, BYPASS_EDGES),
        ("control_3a_no_carryover", t_pref + make_transfer_body("no_carryover"), e_exact),
        ("control_3b_no_burst", t_pref + make_transfer_body("no_burst"), e_exact),
        ("control_3c_diag_cov", t_pref + make_transfer_body("diag_cov"), e_exact),
        ("control_3d_naive_dropout", t_pref + make_transfer_body("naive_dropout"), e_exact),
        ("control_3e_no_motif", t_pref + make_transfer_body("no_motif"), e_exact),
        ("control_3f_no_hmm", t_pref + make_transfer_body("no_hmm"), e_exact),
        ("control_4a_strong_decoupled_plugin", t_pref + make_transfer_body("decoupled_plugin"), e_exact),
        ("control_4b_strong_exact_map", t_pref + make_transfer_body("exact_map"), e_exact),
        ("control_5_r0_winner",
         open(os.path.join(R0_DIR, "transfer.py"), "r", encoding="utf-8").read(),
         open(os.path.join(R0_DIR, "edges.py"), "r", encoding="utf-8").read()),
    ]

    for name, t_src, e_src in jobs:
        if selected and name not in selected:
            continue
        run_one(name, t_src, e_src)


if __name__ == "__main__":
    main()
