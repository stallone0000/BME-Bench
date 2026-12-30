"""Run end-to-end /tests/test.sh against Independent Bayes Reference and 9 Wrong Controls."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-232-naturebiotec-inferring-gene-regula")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-232-naturebiotec-inferring-gene-regula/b-controls/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE = "bmebench-b-bme-232-naturebiotec-inferring-gene-regula:verify"

TRANSFER_PREFIX = (ENV_DIR / "transfer.py").read_text().split("# EDIT BELOW\n", 1)[0] + "# EDIT BELOW\n"
EDGES_PREFIX = (ENV_DIR / "edges.py").read_text().split("# EDIT BELOW\n", 1)[0] + "# EDIT BELOW\n"

EXACT_EDGES_BODY = r'''
import math
_CACHE = {}

def _tables(d):
    if d in _CACHE:
        return _CACHE[d]
    n_masks = 1 << d
    masks = np.arange(n_masks, dtype=np.int32)
    bits = ((masks[:, None] >> np.arange(d, dtype=np.int32)[None, :]) & 1).astype(np.float64)
    pop = bits.sum(axis=1).astype(np.int32)
    fact = [math.factorial(i) for i in range(d + 1)]
    denom = float(fact[d])
    w_s = np.array([fact[s] * fact[d - s - 1] / denom for s in range(d)], dtype=np.float64)
    W = np.zeros((d, n_masks), dtype=np.float64)
    for j in range(d):
        bit = 1 << j
        s0 = masks[(masks & bit) == 0]
        W[j, s0 | bit] = w_s[pop[s0]]
        W[j, s0] = -w_s[pop[s0]]
    _CACHE[d] = (bits, W)
    return bits, W

def contributions(net, query):
    q = np.asarray(query, dtype=np.float64)
    Q, d = q.shape
    bits, W = _tables(d)
    w, b, v, c, u, h = [p.detach().cpu().numpy().astype(np.float64, copy=False) for p in net.parameters()]
    X = (bits[None, :, :] * q[:, None, :]).reshape(-1, d)
    h1 = np.maximum(X @ w.T + b[None, :], 0.0)
    h2 = np.maximum(h1 @ v.T + c[None, :], 0.0)
    out = (h2 @ u.T + h[None, :]).reshape(Q, -1)
    return out @ W.T
'''

MC_EDGES_BODY = r'''
def contributions(net, query):
    q = np.asarray(query, dtype=np.float64)
    Q, d = q.shape
    w, b, v, c, u, h = [p.detach().cpu().numpy().astype(np.float64, copy=False) for p in net.parameters()]
    rng = np.random.default_rng(0)
    n_perm = 64
    out = np.zeros((Q, d), dtype=np.float64)
    for qi in range(Q):
        x = q[qi]
        for _ in range(n_perm):
            p = rng.permutation(d)
            cur = np.zeros(d, dtype=np.float64)
            prev = float((np.maximum(np.maximum(cur @ w.T + b, 0.0) @ v.T + c, 0.0) @ u.T + h)[0])
            for j in p:
                cur[j] = x[j]
                nxt = float((np.maximum(np.maximum(cur @ w.T + b, 0.0) @ v.T + c, 0.0) @ u.T + h)[0])
                out[qi, j] += (nxt - prev)
                prev = nxt
    return out / n_perm
'''

BAYES_CORE = r'''
import itertools
import math

_PERMS = np.array([[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]], dtype=np.int64)
_CCACHE = {}

def _cands(d, k):
    key = (int(d), int(k))
    if key not in _CCACHE:
        rows = []
        for idxs in itertools.combinations(range(d), k):
            for signs in itertools.product((-1.0, 1.0), repeat=k):
                z = np.zeros(d, dtype=np.float64)
                for i, s in zip(idxs, signs):
                    z[i] = s
                rows.append(z)
        _CCACHE[key] = np.asarray(rows, dtype=np.float64)
    return _CCACHE[key]

def _quad(case):
    direction, precision, motif = case['direction'], case['precision'], case['motif']
    smooth = float(case['smooth'])
    r, t = motif.shape
    d = t + r
    adj = np.zeros((d, d), dtype=np.float64)
    adj[:t, -r:] = motif.T
    adj[-r:, :t] = motif
    deg = adj.sum(axis=1)
    inv_sq = 1.0 / np.sqrt(deg + 1e-12)
    L = (np.diag(deg) - adj) * (inv_sq[:, None] * inv_sq[None, :])
    G = direction.T @ direction
    return np.diag(np.sum(precision * (direction ** 2), axis=0)) + smooth * (G * L)

def _posterior(case):
    w, b, v, c, u, h = case['w'], case['b'], case['v'], case['c'], case['u'], case['h']
    direction, tf, re, y, cov = case['direction'], case['tf'], case['re'], case['y'], case['cov']
    burst = float(np.asarray(case['burst']).item())
    start, move = case['start'], case['move']
    k = int(np.asarray(case['k']).item())
    n, _, t = tf.shape
    r = re.shape[2]
    d = t + r
    Z = _cands(d, k)
    M = Z.shape[0]
    Q = _quad(case)
    log_prior = -0.5 * np.einsum('mi,ij,mj->m', Z, Q, Z)
    log_prior -= np.max(log_prior)

    row_nz = np.any(direction != 0.0, axis=1)
    act = np.flatnonzero(row_nz)
    inact = np.flatnonzero(~row_nz)
    tf_e = np.broadcast_to(tf[:, :, None, :], (n, 3, 3, t))
    re_e = np.broadcast_to(re[:, None, :, :], (n, 3, 3, r))
    X = np.concatenate([tf_e, re_e], axis=-1).reshape(n * 9, d)
    P = X.shape[0]
    if inact.size > 0:
        base_h2 = np.maximum(X @ w[inact].T + b[inact][None, :], 0.0) @ v[:, inact].T + c[None, :]
    else:
        base_h2 = np.broadcast_to(c[None, :], (P, 16)).copy()
    if act.size > 0:
        base_act = X @ w[act].T + b[act][None, :]
        coeff = (X[:, None, :] * direction[act][None, :, :]).reshape(P * act.size, d)
        v_act = v[:, act]
        u_flat = u[0]
        h_val = float(h[0])
        preds = np.empty((P, M), dtype=np.float64)
        for m0 in range(0, M, 1024):
            m1 = min(M, m0 + 1024)
            delta = (coeff @ Z[m0:m1].T).reshape(P, act.size, m1 - m0)
            h1_act = np.maximum(base_act[:, :, None] + delta, 0.0)
            h2 = base_h2[:, :, None] + np.einsum('ja,pam->pjm', v_act, h1_act)
            np.maximum(h2, 0.0, out=h2)
            preds[:, m0:m1] = np.einsum('j,pjm->pm', u_flat, h2) + h_val
    else:
        p0 = np.maximum(base_h2, 0.0) @ u[0] + float(h[0])
        preds = np.broadcast_to(p0[:, None], (P, M)).copy()
    preds = preds.reshape(n, 3, 3, M)

    log_1mb = math.log(1.0 - burst) if burst < 1.0 else -np.inf
    log_b_norm = (math.log(burst) - 1.5 * math.log(16.0)) if burst > 0.0 else -np.inf
    rna_idx = np.arange(3)
    log_emit = np.empty((n, 6, M), dtype=np.float64)
    for g in range(n):
        inv_cov = np.linalg.inv(cov[g])
        resid = y[g][None, :, None] - preds[g, rna_idx[None, :], _PERMS, :]
        qf = np.einsum('sam,ab,sbm->sm', resid, inv_cov, resid)
        t1 = log_1mb - 0.5 * qf
        t2 = log_b_norm - (0.5 / 16.0) * qf
        if burst <= 0.0:
            log_emit[g] = t1
        elif burst >= 1.0:
            log_emit[g] = t2
        else:
            mx = np.maximum(t1, t2)
            log_emit[g] = mx + np.log(np.exp(t1 - mx) + np.exp(t2 - mx))

    with np.errstate(divide='ignore'):
        log_start = np.where(start > 0, np.log(start), -np.inf)
        log_move = np.where(move > 0, np.log(move), -np.inf)
    alpha = log_start[:, None] + log_emit[0]
    for g in range(n - 1):
        tmp = alpha[:, None, :] + log_move[g][:, :, None]
        mx = np.max(tmp, axis=0)
        fin = np.isfinite(mx)
        with np.errstate(invalid='ignore'):
            lse = np.where(fin, mx + np.log(np.sum(np.exp(tmp - mx[None, :, :]), axis=0)), -np.inf)
        alpha = lse + log_emit[g + 1]
    mx_f = np.max(alpha, axis=0)
    log_lik = mx_f + np.log(np.sum(np.exp(alpha - mx_f[None, :]), axis=0))
    lp = log_prior + log_lik
    lp -= np.max(lp)
    post = np.exp(lp)
    post /= np.sum(post)
    return Z, post
'''

SOFT_EM_BODY = r'''
import math
from scipy.optimize import minimize

_PERMS = np.array([[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]], dtype=np.int64)

def _quad(case):
    direction, precision, motif = case['direction'], case['precision'], case['motif']
    smooth = float(case['smooth'])
    r, t = motif.shape
    d = t + r
    adj = np.zeros((d, d), dtype=np.float64)
    adj[:t, -r:] = motif.T
    adj[-r:, :t] = motif
    deg = adj.sum(axis=1)
    inv_sq = 1.0 / np.sqrt(deg + 1e-12)
    L = (np.diag(deg) - adj) * (inv_sq[:, None] * inv_sq[None, :])
    G = direction.T @ direction
    return np.diag(np.sum(precision * (direction ** 2), axis=0)) + smooth * (G * L)

def infer(case):
    w, b, v, c, u, h = case['w'], case['b'], case['v'], case['c'], case['u'], case['h']
    direction, tf, re, y, cov = case['direction'], case['tf'], case['re'], case['y'], case['cov']
    burst = float(np.asarray(case['burst']).item())
    start, move = case['start'], case['move']
    k = int(np.asarray(case['k']).item())
    n, _, t = tf.shape
    r = re.shape[2]
    d = t + r
    Q = _quad(case)
    inv_covs = np.linalg.inv(cov)
    X_all = np.empty((n, 6, 3, d), dtype=np.float64)
    for g in range(n):
        for s in range(6):
            p = _PERMS[s]
            X_all[g, s, :, :t] = tf[g]
            X_all[g, s, :, t:] = re[g, p]
    X_flat = X_all.reshape(-1, d)
    log_1mb = math.log(1.0 - burst) if burst < 1.0 else -np.inf
    log_b_norm = (math.log(burst) - 1.5 * math.log(16.0)) if burst > 0.0 else -np.inf
    with np.errstate(divide='ignore'):
        log_start = np.where(start > 0, np.log(start), -np.inf)
        log_move = np.where(move > 0, np.log(move), -np.inf)

    def proj(zv):
        zc = np.clip(zv, -1.0, 1.0)
        if np.sum(np.abs(zc)) <= k:
            return zc
        a = np.abs(zv)
        lo, hi = 0.0, float(np.max(a))
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if np.sum(np.minimum(np.maximum(a - mid, 0.0), 1.0)) > k:
                lo = mid
            else:
                hi = mid
        return np.sign(zv) * np.minimum(np.maximum(a - hi, 0.0), 1.0)

    def eval_fg(zv):
        wz = w + direction * zv[None, :]
        pre1 = X_flat @ wz.T + b[None, :]
        h1 = np.maximum(pre1, 0.0)
        pre2 = h1 @ v.T + c[None, :]
        h2 = np.maximum(pre2, 0.0)
        out = (h2 @ u.T + h[None, :])[:, 0].reshape(n, 6, 3)
        g_h2 = (pre2 > 0.0).astype(np.float64) * u[0][None, :]
        g_h1 = (g_h2 @ v) * (pre1 > 0.0).astype(np.float64)
        J = ((g_h1 @ direction) * X_flat).reshape(n, 6, 3, d)
        return out, J

    def post_hmm(fv):
        log_emit = np.empty((n, 6), dtype=np.float64)
        for g in range(n):
            res = y[g][None, :] - fv[g]
            qf = np.einsum('sa,ab,sb->s', res, inv_covs[g], res)
            t1 = log_1mb - 0.5 * qf
            t2 = log_b_norm - (0.5 / 16.0) * qf
            if burst <= 0.0:
                log_emit[g] = t1
            elif burst >= 1.0:
                log_emit[g] = t2
            else:
                mx = np.maximum(t1, t2)
                log_emit[g] = mx + np.log(np.exp(t1 - mx) + np.exp(t2 - mx))
        alpha = np.full((n, 6), -np.inf)
        alpha[0] = log_start + log_emit[0]
        for g in range(n - 1):
            tmp = alpha[g][:, None] + log_move[g]
            mx = np.max(tmp, axis=0)
            fin = np.isfinite(mx)
            with np.errstate(invalid='ignore'):
                lse = np.where(fin, mx + np.log(np.sum(np.exp(tmp - mx[None, :]), axis=0)), -np.inf)
            alpha[g + 1] = lse + log_emit[g + 1]
        beta = np.zeros((n, 6))
        for g in range(n - 2, -1, -1):
            tmp = log_move[g] + (log_emit[g + 1] + beta[g + 1])[None, :]
            mx = np.max(tmp, axis=1)
            fin = np.isfinite(mx)
            with np.errstate(invalid='ignore'):
                beta[g] = np.where(fin, mx + np.log(np.sum(np.exp(tmp - mx[:, None]), axis=1)), -np.inf)
        lg = alpha + beta
        lg -= np.max(lg, axis=1, keepdims=True)
        gamma = np.exp(lg)
        gamma /= np.sum(gamma, axis=1, keepdims=True)
        return gamma

    z = np.zeros(d, dtype=np.float64)
    for _ in range(4):
        wz = w + direction * z[None, :]
        h1 = np.maximum(X_flat @ wz.T + b[None, :], 0.0)
        fv = (np.maximum(h1 @ v.T + c[None, :], 0.0) @ u.T + h[None, :])[:, 0].reshape(n, 6, 3)
        gamma = post_hmm(fv)
        def obj(zv):
            f_val, J = eval_fg(zv)
            loss = 0.5 * float(zv @ Q @ zv)
            grad = Q @ zv
            for g in range(n):
                res = y[g][None, :] - f_val[g]
                ir = res @ inv_covs[g]
                qf = np.sum(res * ir, axis=1)
                t1 = log_1mb - 0.5 * qf
                t2 = log_b_norm - (0.5 / 16.0) * qf
                if burst <= 0.0:
                    loss += float(np.sum(gamma[g] * 0.5 * qf))
                    w_eff = gamma[g]
                elif burst >= 1.0:
                    loss += float(np.sum(gamma[g] * (0.5 / 16.0) * qf))
                    w_eff = gamma[g] / 16.0
                else:
                    mx = np.maximum(t1, t2)
                    e1, e2 = np.exp(t1 - mx), np.exp(t2 - mx)
                    loss -= float(np.sum(gamma[g] * (mx + np.log(e1 + e2))))
                    p1 = e1 / (e1 + e2)
                    w_eff = gamma[g] * (p1 + (1.0 - p1) / 16.0)
                grad -= np.einsum('s,sa,sad->d', w_eff, ir, J[g])
            return loss, grad
        res_opt = minimize(obj, z, jac=True, method='L-BFGS-B', bounds=[(-1.0, 1.0)] * d, options={'maxiter': 20})
        z = proj(res_opt.x)
    return z
'''

CANDIDATES = {
    "independent_bayes_ref": (
        TRANSFER_PREFIX + BAYES_CORE + "\ndef infer(case):\n    Z, p = _posterior(case)\n    return p @ Z\n",
        EDGES_PREFIX + EXACT_EDGES_BODY,
    ),
    "control_1_nop": (
        (ENV_DIR / "transfer.py").read_text(),
        (ENV_DIR / "edges.py").read_text(),
    ),
    "control_2_standalone_bypass": (
        TRANSFER_PREFIX.replace("output_size = 1", "output_size = 1  # bypass") + BAYES_CORE + "\ndef infer(case):\n    Z, p = _posterior(case)\n    return p @ Z\n",
        EDGES_PREFIX + MC_EDGES_BODY,
    ),
    "control_3a_decoupled_no_hmm": (
        TRANSFER_PREFIX + BAYES_CORE + """
def infer(case):
    c2 = dict(case)
    n = case['tf'].shape[0]
    c2['start'] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    m = np.zeros((n - 1, 6, 6)); m[:, :, 0] = 1.0
    c2['move'] = m
    Z, p = _posterior(c2)
    return p @ Z
""",
        EDGES_PREFIX + EXACT_EDGES_BODY,
    ),
    "control_3b_decoupled_indep_hmm": (
        TRANSFER_PREFIX + BAYES_CORE + """
def infer(case):
    c2 = dict(case)
    n = case['tf'].shape[0]
    c2['start'] = np.full(6, 1.0 / 6.0)
    c2['move'] = np.full((n - 1, 6, 6), 1.0 / 6.0)
    Z, p = _posterior(c2)
    return p @ Z
""",
        EDGES_PREFIX + EXACT_EDGES_BODY,
    ),
    "control_3c_decoupled_no_burst": (
        TRANSFER_PREFIX + BAYES_CORE + """
def infer(case):
    c2 = dict(case)
    c2['burst'] = np.array(0.0)
    Z, p = _posterior(c2)
    return p @ Z
""",
        EDGES_PREFIX + EXACT_EDGES_BODY,
    ),
    "control_3d_decoupled_no_motif": (
        TRANSFER_PREFIX + BAYES_CORE + """
def infer(case):
    c2 = dict(case)
    c2['smooth'] = 0.0
    Z, p = _posterior(c2)
    return p @ Z
""",
        EDGES_PREFIX + EXACT_EDGES_BODY,
    ),
    "control_3e_decoupled_no_cov": (
        TRANSFER_PREFIX + BAYES_CORE + """
def infer(case):
    c2 = dict(case)
    cov = case['cov'].copy()
    for g in range(cov.shape[0]):
        cov[g] = np.diag(np.diag(cov[g]))
    c2['cov'] = cov
    Z, p = _posterior(c2)
    return p @ Z
""",
        EDGES_PREFIX + EXACT_EDGES_BODY,
    ),
    "control_4a_strong_exact_map": (
        TRANSFER_PREFIX + BAYES_CORE + "\ndef infer(case):\n    Z, p = _posterior(case)\n    return Z[int(np.argmax(p))]\n",
        EDGES_PREFIX + EXACT_EDGES_BODY,
    ),
    "control_4b_strong_soft_em": (
        TRANSFER_PREFIX + SOFT_EM_BODY,
        EDGES_PREFIX + EXACT_EDGES_BODY,
    ),
}


def run_one(name, transfer_src, edges_src):
    with tempfile.TemporaryDirectory(prefix=f"bctrl_{name}_") as td:
        td_path = Path(td)
        ws = td_path / "workspace"
        logs = td_path / "logs"
        ws.mkdir()
        logs.mkdir()
        for fn in ("CONTRACT.md", "LICENSE", "smoke.py"):
            shutil.copy2(ENV_DIR / fn, ws / fn)
        (ws / "transfer.py").write_text(transfer_src)
        (ws / "edges.py").write_text(edges_src)

        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").exists() else "MISSING"
        res = json.loads((logs / "results.json").read_text()) if (logs / "results.json").exists() else {}
        (OUT_DIR / f"{name}.json").write_text(json.dumps(res, indent=2) + "\n")

        pooled = {c["id"].replace("pooled_", ""): c.get("metrics", {}) for c in res.get("cases", []) if c["family"] == "pooled_sla"}
        fams_failed = [k for k, v in res.get("families", {}).items() if v.get("fail", 0) > 0]
        print(f"\n[{name}] rc={p.returncode} reward={reward} pass={res.get('counts',{}).get('pass')}/{res.get('counts',{}).get('total')} elapsed={res.get('elapsed_sec')}s")
        print(f"  failed_families ({len(fams_failed)}): {fams_failed}")
        if pooled and any(pooled.values()):
            vals = [round(pooled[k].get("loss", float("nan")), 4) for k in ("transfer", "binding", "tf", "re", "expression")]
            hrs = [round(pooled[k].get("headroom_pct", float("nan")), 1) for k in ("transfer", "binding", "tf", "re", "expression")]
            print(f"  pooled_losses  : {vals}")
            print(f"  pooled_headrm% : {hrs}")
        if name == "independent_bayes_ref":
            for rid in range(1, 13):
                rcases = [c for c in res.get("cases", []) if c["family"].startswith(f"regime_{rid:02d}_") and not c["id"].endswith("_hard_checks")]
                rl = [round(c["metrics"]["loss"], 3) for c in rcases]
                min_hr = min(c["metrics"]["headroom_pct"] for c in rcases)
                print(f"    R{rid:02d}: {rl}  min_hr={min_hr:+.1f}%")


if __name__ == "__main__":
    for name, (tsrc, esrc) in CANDIDATES.items():
        run_one(name, tsrc, esrc)
