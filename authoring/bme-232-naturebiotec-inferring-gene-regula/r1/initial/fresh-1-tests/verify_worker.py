"""Independent hidden verifier for local atlas transfer and edge audit."""
import argparse
import hashlib
import importlib
import itertools
import json
import math
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch


# Expected SHA-256 of immutable file prefixes up to and including '# EDIT BELOW\n'
EXPECTED_PREFIX_SHA256 = {
    "transfer.py": "76b2ef898a5aaab07d05387256bf011d30f0b468c16621b1a844d3636a092d94",
    "edges.py": "b4bb98446a34fb780fc7078ad0667d5c4568b5a9f8ca7453b24b789b44cb08fa",
}

PERMS = np.array([
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
], dtype=np.int64)

READOUT_NAMES = ("transfer", "binding", "tf", "re", "expression")
SEED = 2118223833
CAPS = np.array([
    [0.568, 0.621, 0.556, 0.581, 0.515],
    [0.431, 0.474, 0.415, 0.423, 0.371],
    [0.497, 0.545, 0.468, 0.497, 0.445],
    [0.353, 0.377, 0.329, 0.345, 0.315],
    [0.454, 0.495, 0.434, 0.453, 0.404],
])

A_STAB = np.array([1.0, 0.05, 0.16, 0.16, 0.5], dtype=np.float64)

HARD_COORD_TOL = 1.0 + 1e-8
HARD_ALLOC_TOL = 2e-6
MAX_RSS_MIB = 3072.0
GENES_PER_REGIME = 896
WAVES = 6

BASE_CFG = dict(
    w_col_norm=1.8,
    dir_col_norm=0.95,
    b_scale=0.12,
    b_shift=0.15,
    v_row_norm=1.6,
    c_scale=0.12,
    c_shift=0.15,
    u_norm=2.0,
    prec_scale=1.45,
    prec_hetero=True,
)


def _rc(**kw):
    cfg = dict(BASE_CFG)
    cfg.update(kw)
    if "dropout_eval" not in cfg:
        cfg["dropout_eval"] = cfg.get("dropout_obs", 0.15)
    return cfg


REGIMES = [
    _rc(n=3, sigma=.117, rho_cov=.50, burst=.12, hmm_mode='sticky',
        retention=.62, scatter=.36, shift=.31, smooth=4.0),
    _rc(n=4, sigma=.111, rho_cov=.83, burst=.22, hmm_mode='cyclic_drift',
        retention=.73, scatter=.43, shift=.37, smooth=7.0, dir_aligned=True,
        dir_mixed_sign=True, motif_mode='dense', cov_hetero=True),
    _rc(n=3, sigma=.105, rho_cov=.67, burst=.15, hmm_mode='block_zero',
        retention=.56, scatter=.28, shift=.28, smooth=5.0, motif_mode='isolated',
        dropout_obs=.31, dropout_eval=.22, rho_tf=.57, cov_hetero=True),
    _rc(n=4, sigma=.124, rho_cov=.72, burst=.19, hmm_mode='nonstationary',
        retention=.69, scatter=.32, shift=.43, smooth=8.0, motif_mode='block',
        dir_aligned=True, dir_mixed_sign=True, dropout_obs=.17, b_shift=.05)
]
PANELS = [(6,2),(7,3),(8,2),(6,3),(9,2),(7,2),(8,3),(8,2),
          (7,2),(9,3),(8,2),(7,3),(6,2),(10,2),(7,2),(11,4)]

_ALLOC_CACHE = {}
_CAND_CACHE = {}


def _alloc_tables(d):
    if d in _ALLOC_CACHE:
        return _ALLOC_CACHE[d]
    n_masks = 1 << d
    masks = np.arange(n_masks, dtype=np.int32)
    bits = ((masks[:, None] >> np.arange(d, dtype=np.int32)[None, :]) & 1).astype(np.float64)
    pop = bits.sum(axis=1).astype(np.int32)
    fact = [math.factorial(i) for i in range(d + 1)]
    denom = float(fact[d])
    w_by_s = np.array([fact[s] * fact[d - s - 1] / denom for s in range(d)], dtype=np.float64)
    W = np.zeros((d, n_masks), dtype=np.float64)
    for j in range(d):
        bit = 1 << j
        s_without = masks[(masks & bit) == 0]
        s_with = s_without | bit
        wts = w_by_s[pop[s_without]]
        W[j, s_with] = wts
        W[j, s_without] = -wts
    _ALLOC_CACHE[d] = (bits, W)
    return bits, W


def exact_allocation(w, b, v, c, u, h, query):
    """Exact uniform-order marginal allocation at query (Q, d) in float64."""
    q_arr = np.asarray(query, dtype=np.float64)
    Q, d = q_arr.shape
    bits, W = _alloc_tables(d)
    X = (bits[None, :, :] * q_arr[:, None, :]).reshape(-1, d)
    h1 = X @ w.T + b[None, :]
    np.maximum(h1, 0.0, out=h1)
    h2 = h1 @ v.T + c[None, :]
    np.maximum(h2, 0.0, out=h2)
    out = (h2 @ u.T + h[None, :]).reshape(Q, -1)
    return out @ W.T


def forward_np(w, b, v, c, u, h, X):
    h1 = np.maximum(X @ w.T + b[None, :], 0.0)
    h2 = np.maximum(h1 @ v.T + c[None, :], 0.0)
    return (h2 @ u.T + h[None, :])[:, 0]


def get_candidates(d, k):
    key = (int(d), int(k))
    if key in _CAND_CACHE:
        return _CAND_CACHE[key]
    rows = []
    for idxs in itertools.combinations(range(d), k):
        for signs in itertools.product((-1.0, 1.0), repeat=k):
            z = np.zeros(d, dtype=np.float64)
            for idx, s in zip(idxs, signs):
                z[idx] = s
            rows.append(z)
    Z = np.asarray(rows, dtype=np.float64)
    _CAND_CACHE[key] = Z
    return Z


def penalty_quad_matrix(case):
    direction = case["direction"]
    precision = case["precision"]
    motif = case["motif"]
    smooth = float(case["smooth"])
    r, t = motif.shape
    d = t + r
    adj = np.zeros((d, d), dtype=np.float64)
    adj[:t, -r:] = motif.T
    adj[-r:, :t] = motif
    deg_raw = adj.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(deg_raw + 1e-12)
    L = (np.diag(deg_raw) - adj) * (inv_sqrt[:, None] * inv_sqrt[None, :])
    G = direction.T @ direction
    diag_ewc = np.sum(precision * (direction ** 2), axis=0)
    return np.diag(diag_ewc) + smooth * (G * L)


def ref_cosine_similarity_0(X):
    norms = (X ** 2).sum(axis=1) ** 0.5
    A = X.T / (norms + norms.mean() / 1000000.0)
    return np.dot(A.T, A)


def compute_readouts(case, z, probes):
    w = case["w"] + case["direction"] * z[None, :]
    b, v, c, u, h = case["b"], case["v"], case["c"], case["u"], case["h"]
    t = case["tf"].shape[2]
    corr = ref_cosine_similarity_0(w.T)[:t, t:]
    A = exact_allocation(w, b, v, c, u, h, case["query"])
    A_tf = A[:, :t]
    A_re = A[:, t:]
    r_tf = np.vstack([A_tf, 2.0 * np.abs(A_tf).mean(axis=0, keepdims=True)])
    r_re = np.vstack([A_re, 2.0 * np.abs(A_re).mean(axis=0, keepdims=True)])
    r_expr = forward_np(w, b, v, c, u, h, probes)
    return (z, corr, r_tf, r_re, r_expr), A


# ---------------------------------------------------------------------------
# Independent Hidden Workload Generators
# ---------------------------------------------------------------------------


def make_hmm(rng, n, mode):
    if mode == "sticky":
        start = np.array([0.22, 0.16, 0.16, 0.16, 0.15, 0.15], dtype=np.float64)
        stay = 0.90
        move_one = np.full((6, 6), (1.0 - stay) / 5.0, dtype=np.float64)
        np.fill_diagonal(move_one, stay)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == "strong_sticky_scrambled":
        start = np.array([0.03, 0.25, 0.24, 0.16, 0.16, 0.16], dtype=np.float64)
        stay = 0.93
        move_one = np.full((6, 6), (1.0 - stay) / 5.0, dtype=np.float64)
        np.fill_diagonal(move_one, stay)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == "near_uniform":
        start = np.array([0.18, 0.18, 0.16, 0.16, 0.16, 0.16], dtype=np.float64)
        stay = 0.35
        move_one = np.full((6, 6), (1.0 - stay) / 5.0, dtype=np.float64)
        np.fill_diagonal(move_one, stay)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == "cyclic_drift":
        start = np.array([0.08, 0.32, 0.20, 0.20, 0.10, 0.10], dtype=np.float64)
        move_one = np.full((6, 6), 0.01, dtype=np.float64)
        for i in range(6):
            move_one[i, i] = 0.20
            move_one[i, (i + 1) % 6] = 0.76
        move_one /= move_one.sum(axis=1, keepdims=True)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == "antidiag_switch":
        start = np.array([0.12, 0.22, 0.22, 0.16, 0.14, 0.14], dtype=np.float64)
        move_one = np.full((6, 6), 0.015, dtype=np.float64)
        for i in range(6):
            move_one[i, 5 - i] = 0.925
        move_one /= move_one.sum(axis=1, keepdims=True)
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == "nonstationary":
        start = rng.dirichlet(np.array([1.0, 2.2, 2.2, 1.6, 1.5, 1.5]))
        move = np.empty((n - 1, 6, 6), dtype=np.float64)
        for g in range(n - 1):
            if g % 2 == 0:
                m = np.full((6, 6), 0.015)
                np.fill_diagonal(m, 0.925)
            else:
                m = np.full((6, 6), 0.015)
                for i in range(6):
                    m[i, (i + 2) % 6] = 0.925
            move[g] = m / m.sum(axis=1, keepdims=True)
    elif mode == "block_zero":
        start = np.array([0.0, 0.4, 0.3, 0.3, 0.0, 0.0], dtype=np.float64)
        move_one = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            move_one[i, i] = 0.80
            move_one[i, (i + 1) % 6] = 0.20
        move = np.tile(move_one, (n - 1, 1, 1))
    elif mode == "deterministic":
        start = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        move_one = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            move_one[i, (i + 1) % 6] = 1.0
        move = np.tile(move_one, (n - 1, 1, 1))
    else:
        raise ValueError(f"Unknown HMM mode: {mode}")
    return start, move


def make_cov(rng, n, sigma, rho_cov=0.0, hetero=False):
    cov = np.empty((n, 3, 3), dtype=np.float64)
    for g in range(n):
        scales = sigma * rng.uniform(0.6, 1.5, size=3) if hetero else np.full(3, sigma, dtype=np.float64)
        if rho_cov != 0.0:
            r_g = rho_cov if not hetero else rng.uniform(0.5 * rho_cov, rho_cov)
            C = np.full((3, 3), r_g, dtype=np.float64)
            np.fill_diagonal(C, 1.0)
        else:
            C = np.eye(3, dtype=np.float64)
        cov[g] = C * np.outer(scales, scales)
    return cov


def generate_gene(rng, cfg):
    d = cfg["d"]
    t = d // 2
    r = d - t
    k = cfg["k"]
    n_act = cfg.get("n_act", 6)

    w = rng.standard_normal((64, d))
    w = w / np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-12) * (
        cfg.get("w_col_norm", 1.8) * rng.uniform(0.88, 1.12, size=(1, d))
    )
    b = rng.standard_normal(64) * cfg.get("b_scale", 0.12) + cfg.get("b_shift", 0.15)
    v = rng.standard_normal((16, 64))
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12) * cfg.get("v_row_norm", 1.6)
    c = rng.standard_normal(16) * cfg.get("c_scale", 0.12) + cfg.get("c_shift", 0.15)
    u = rng.standard_normal((1, 16))
    u = u / np.maximum(np.linalg.norm(u), 1e-12) * cfg.get("u_norm", 2.0)
    h = rng.standard_normal(1) * 0.1

    direction = np.zeros((64, d), dtype=np.float64)
    if n_act > 0:
        act_rows = rng.choice(64, size=n_act, replace=False)
        dir_col_norm = cfg.get("dir_col_norm", 0.95)
        if cfg.get("dir_aligned", False):
            base_vec = rng.standard_normal((n_act, 1))
            signs = rng.choice([-1.0, 1.0], size=(1, d)) if cfg.get("dir_mixed_sign", False) else np.ones((1, d))
            raw = 0.72 * (base_vec * signs) + 0.69 * rng.standard_normal((n_act, d))
        else:
            base_vec = rng.standard_normal((n_act, 1))
            raw = 0.45 * base_vec + 0.89 * rng.standard_normal((n_act, d))
        raw = raw / np.maximum(np.linalg.norm(raw, axis=0, keepdims=True), 1e-12) * dir_col_norm
        direction[act_rows] = raw

    if cfg.get("prec_hetero", False):
        col_prec = np.exp(rng.uniform(-0.9, 1.1, size=(1, d)))
        precision = col_prec * rng.uniform(0.75, 1.25, size=(64, d)) * cfg.get("prec_scale", 1.45)
    else:
        precision = rng.uniform(0.7, 1.3, size=(64, d)) * cfg.get("prec_scale", 0.60)

    motif_mode = cfg.get("motif_mode", "sparse")
    if motif_mode == "zero":
        motif = np.zeros((r, t), dtype=np.float64)
    elif motif_mode == "sparse":
        motif = np.abs(rng.standard_normal((r, t))) * (rng.random((r, t)) < 0.55)
        if np.all(motif == 0):
            motif[0, 0] = 1.0
    elif motif_mode == "isolated":
        motif = np.abs(rng.standard_normal((r, t))) * (rng.random((r, t)) < 0.65)
        motif[0, :] = 0.0
        motif[:, 0] = 0.0
    elif motif_mode == "dense":
        motif = np.abs(rng.standard_normal((r, t))) + 0.3
    elif motif_mode == "block":
        motif = np.zeros((r, t), dtype=np.float64)
        for i in range(r):
            motif[i, i % t] = rng.uniform(0.8, 2.0)
            if t > 1 and rng.random() < 0.4:
                motif[i, (i + 1) % t] = rng.uniform(0.3, 1.0)
    else:
        motif = np.abs(rng.standard_normal((r, t)))

    smooth = float(cfg.get("smooth", 5.0))
    case = dict(
        w=w, b=b, v=v, c=c, u=u, h=h,
        direction=direction, precision=precision,
        motif=motif, smooth=smooth,
        k=np.array(k, dtype=np.int64),
    )

    Z = get_candidates(d, k)
    Q = penalty_quad_matrix(case)
    log_p = -0.5 * np.einsum("mi,ij,mj->m", Z, Q, Z)
    log_p -= np.max(log_p)
    probs = np.exp(log_p)
    probs /= probs.sum()
    truths = Z[rng.choice(len(Z), 2, p=probs)].copy()
    # Conditional accessibility model. Isolated nodes retain residual variability.
    load = motif.T.copy()
    load /= np.maximum(1e-12, np.linalg.norm(load, axis=0))
    scatter = rng.uniform(.8, 1.2, r) * cfg.get("scatter", .4)
    scatter[~load.any(0)] = 1.
    case.update(load=load, scatter=scatter)
    return case, truths


def stream(rng, cfg):
    base, truth = generate_gene(rng, cfg)
    t, r = base['load'].shape
    def profiles(count, dropout):
        rho = cfg.get('rho_tf', .3)
        tf = rng.normal(size=(count,t))*np.sqrt(1-rho) + rng.normal(size=(count,1))*np.sqrt(rho)
        re = tf @ base['load'] + rng.normal(size=(count,r))*base['scatter']
        re[rng.random(re.shape) < dropout] = 0.
        return np.hstack((tf,re))
    tank = outlet = 0.
    lane = sign = None
    state = {}
    for epoch in range(WAVES):
        source = epoch % 2
        n = cfg['n']
        start, chain = make_hmm(rng,n+1,cfg.get('hmm_mode','sticky'))
        retain = np.clip(cfg.get('retention',.6)+rng.uniform(-.14,.14,(n,2)),.05,.95)
        keep = rng.uniform(.75,.99,n)
        shift = cfg.get('shift',.35) * rng.normal(size=(n,3))
        panel = profiles(3*n, cfg.get('dropout_obs',.11))
        tf = panel[:,:t].reshape(n,3,t).copy()
        re = np.empty((n,3,r))
        means = [forward_np(base['w']+base['direction']*z, base['b'], base['v'],
                            base['c'],base['u'],base['h'],panel).reshape(n,3) for z in truth]
        cov = make_cov(rng,n,cfg['sigma'],cfg.get('rho_cov',.4),cfg.get('cov_hetero',False))
        burst = cfg.get('burst',.15)
        y = np.empty((n,3))
        for g,(a,b) in enumerate(retain):
            # Serial mixing with unit mass in each compartment.
            tank = a*tank+(1-a)*source
            outlet = b*outlet+(1-b)*tank
            old = lane
            lane = rng.choice(6,p=start if old is None else chain[g,old])
            if lane != old:
                sign = rng.choice([-1,1])
            elif rng.random() >= keep[g]:
                sign *= -1
            re[g,PERMS[lane]] = panel[3*g:3*g+3,t:]
            noise = np.linalg.cholesky(cov[g]) @ rng.normal(size=3)
            y[g] = ((1-outlet)*means[0][g]+outlet*means[1][g]+sign*shift[g]
                    + noise*(4 if rng.random()<burst else 1))
        query = profiles(4,cfg['dropout_eval'])
        probes = profiles(20,cfg['dropout_eval'])
        yield dict(base,tf=tf,re=re,y=y,cov=cov,burst=np.array(burst),start=start,
                   bridge=chain[0],move=chain[1:],query=query,source=source,epoch=epoch,
                   keep=keep,shift=shift,retain=retain,state=state), truth[source], probes


def snapshot_case(case):
    return {k:(v.shape,v.dtype,v.tobytes()) if isinstance(v,np.ndarray) else v
            for k,v in case.items() if k!='state'}


def check_unmodified(case, snap):
    if 'state' not in case or snap != snapshot_case(case):
        return 'mutated input'
    return None

def validate_z(z_raw, d, k):
    try:
        z = np.asarray(z_raw, dtype=np.float64)
    except Exception as exc:
        return None, f"cannot convert infer output to float64: {exc}"
    if np.iscomplexobj(z_raw):
        return None, "complex output not allowed"
    if z.shape != (d,):
        return None, f"bad shape {z.shape}, expected ({d},)"
    if not np.all(np.isfinite(z)):
        return None, "non-finite entries in transfer estimate"
    max_abs = float(np.max(np.abs(z)))
    l1_norm = float(np.sum(np.abs(z)))
    if max_abs > HARD_COORD_TOL:
        return None, f"max(|z|)={max_abs:.12g} exceeds 1+1e-8"
    if l1_norm > float(k) + 1e-8:
        return None, f"sum(|z|)={l1_norm:.12g} exceeds k+1e-8 ({k})"
    return z, None


def validate_alloc(a_raw, a_exact, d):
    try:
        a = np.asarray(a_raw, dtype=np.float64)
    except Exception as exc:
        return None, f"cannot convert contributions output to float64: {exc}"
    if np.iscomplexobj(a_raw):
        return None, "complex allocation output not allowed"
    if a.shape != (4, d):
        return None, f"bad allocation shape {a.shape}, expected (4, {d})"
    if not np.all(np.isfinite(a)):
        return None, "non-finite entries in allocation"
    max_err = float(np.max(np.abs(a - a_exact)))
    if max_err > HARD_ALLOC_TOL:
        return max_err, f"allocation max abs err {max_err:.3e} exceeds {HARD_ALLOC_TOL:.1e}"
    return max_err, None


def run_verifier(workspace_dir: Path):
    torch.set_num_threads(1)
    t_start = time.perf_counter()

    cases_log = []
    families_summary = {}

    def record(case_id, family, passed, detail="", metrics=None):
        entry = {"id": case_id, "family": family, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases_log.append(entry)
        fam = families_summary.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 0A: Prefix preservation & upstream anti-bypass checks
    # ------------------------------------------------------------------
    prefix_ok = True
    for fname, expected_sha in EXPECTED_PREFIX_SHA256.items():
        fpath = workspace_dir / fname
        if not fpath.is_file():
            record(f"prefix_{fname}", "contract_prefix_and_isolation", False, f"missing {fpath}")
            prefix_ok = False
            continue
        raw = fpath.read_text(encoding="utf-8")
        marker = "# EDIT BELOW\n"
        if marker not in raw:
            record(f"prefix_{fname}", "contract_prefix_and_isolation", False, f"missing '# EDIT BELOW' marker in {fname}")
            prefix_ok = False
            continue
        prefix = raw.split(marker, 1)[0] + marker
        actual_sha = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
        ok = (actual_sha == expected_sha)
        record(
            f"prefix_{fname}",
            "contract_prefix_and_isolation",
            ok,
            "exact prefix match" if ok else f"prefix sha mismatch: got {actual_sha}",
        )
        if not ok:
            prefix_ok = False

    # Import candidate modules from workspace
    sys.path.insert(0, str(workspace_dir))
    transfer = None
    edges = None
    try:
        transfer = importlib.import_module("transfer")
        edges = importlib.import_module("edges")
        has_callables = callable(getattr(transfer, "infer", None)) and callable(getattr(edges, "contributions", None))
        record(
            "import_and_callables",
            "contract_prefix_and_isolation",
            has_callables,
            "imported transfer.infer and edges.contributions" if has_callables else "missing callable infer/contributions",
        )
        if not has_callables:
            return _finalize(cases_log, families_summary, t_start)
    except Exception as exc:
        record("import_and_callables", "contract_prefix_and_isolation", False, f"import failed: {exc}")
        return _finalize(cases_log, families_summary, t_start)

    # Anti-bypass check: verify upstream functions (model, penalty, network) were not monkey-patched below # EDIT BELOW
    try:
        rng_chk = np.random.default_rng(13579)
        chk_case, _, _ = next(stream(rng_chk, _rc(id=0, name="chk", d=6, k=2, n=3, n_act=4, sigma=0.2, smooth=2.0, hmm_mode="sticky")))
        z_test = np.array([1.0, 0.0, -1.0, 0.0, 0.5, 0.0], dtype=np.float64)
        net_test = transfer.model(chk_case, z_test)
        p_got = float(transfer.penalty(chk_case, z_test).item())
        p_ref = float(z_test @ penalty_quad_matrix(chk_case) @ z_test)
        w_got = list(net_test.parameters())[0].detach().numpy()
        w_ref = chk_case["w"] + chk_case["direction"] * z_test[None, :]
        c_got, _, _ = edges.network(net_test, np.ones((4, 6)), 3)
        c_ref = ref_cosine_similarity_0(w_ref.T)[:3, 3:]
        upstream_ok = (
            abs(p_got - p_ref) < 1e-10
            and np.max(np.abs(w_got - w_ref)) < 1e-12
            and np.max(np.abs(c_got - c_ref)) < 1e-12
        )
        record(
            "upstream_integrity",
            "contract_prefix_and_isolation",
            upstream_ok,
            "upstream model/penalty/network verified unmodified" if upstream_ok else "upstream functions altered",
        )
    except Exception as exc:
        record("upstream_integrity", "contract_prefix_and_isolation", False, f"upstream check raised: {exc}")
        return _finalize(cases_log, families_summary, t_start)

    # ------------------------------------------------------------------
    # Family 0B: Standalone Adversarial Allocation Exactness (d=4..11)
    # ------------------------------------------------------------------
    rng_alloc = np.random.default_rng(404101)
    for d in range(4, 12):
        w = rng_alloc.standard_normal((64, d)) * 0.4
        b = rng_alloc.standard_normal(64) * 0.3
        v = rng_alloc.standard_normal((16, 64)) * 0.25
        c = rng_alloc.standard_normal(16) * 0.3
        u = rng_alloc.standard_normal((1, 16)) * 0.5
        h = rng_alloc.standard_normal(1) * 0.4
        case_stub = dict(w=w, b=b, v=v, c=c, u=u, h=h, direction=np.zeros((64, d)))
        net = transfer.model(case_stub, np.zeros(d))
        query = rng_alloc.standard_normal((4, d)) * 1.4
        # Adversarial query patterns: all-zero row, single nonzero feature, large negative/positive values
        query[0, :] = 0.0
        query[1, :] = 0.0
        query[1, d - 1] = -2.75
        query[2, 0] = 0.0
        query[3, :] *= 2.5
        q_bytes = query.tobytes()
        try:
            with torch.no_grad():
                a_got = edges.contributions(net, query)
            if query.tobytes() != q_bytes:
                record(f"alloc_standalone_d{d}", "allocation_adversarial_exactness", False, "query array mutated")
                continue
            a_exact = exact_allocation(w, b, v, c, u, h, query)
            max_err, err_msg = validate_alloc(a_got, a_exact, d)
            if err_msg is not None:
                record(f"alloc_standalone_d{d}", "allocation_adversarial_exactness", False, err_msg)
                continue
            # Also check efficiency axiom: sum_j phi_j == f(x) - f(0) and zero row == 0
            f_q = forward_np(w, b, v, c, u, h, query)
            f_0 = forward_np(w, b, v, c, u, h, np.zeros((1, d)))[0]
            eff_err = float(np.max(np.abs(np.asarray(a_got, dtype=np.float64).sum(axis=1) - (f_q - f_0))))
            zero_row_err = float(np.max(np.abs(np.asarray(a_got, dtype=np.float64)[0])))
            ok = (eff_err <= 2e-5) and (zero_row_err <= HARD_ALLOC_TOL)
            record(
                f"alloc_standalone_d{d}",
                "allocation_adversarial_exactness",
                ok,
                f"max_err={max_err:.2e}, eff_err={eff_err:.2e}, zero_row_err={zero_row_err:.2e}",
                metrics={"max_abs_err": max_err, "efficiency_err": eff_err},
            )
        except Exception as exc:
            record(f"alloc_standalone_d{d}", "allocation_adversarial_exactness", False, f"exception: {exc}")

    # ------------------------------------------------------------------
    # Family 0C: Boundary Conditions, Determinism & Zero Leakage
    # ------------------------------------------------------------------
    boundary_specs = [
        ("b1_zero_burst_zero_motif", _rc(id=101, name="b1", d=4, k=1, n=2, n_act=3, sigma=0.15, burst=0.0, smooth=0.0, motif_mode="zero", hmm_mode="sticky")),
        ("b2_full_burst_one", _rc(id=102, name="b2", d=5, k=2, n=3, n_act=4, sigma=0.15, burst=1.0, smooth=3.0, motif_mode="sparse", hmm_mode="sticky")),
        ("b3_deterministic_hmm_zeros", _rc(id=103, name="b3", d=6, k=2, n=4, n_act=5, sigma=0.20, burst=0.1, smooth=2.0, motif_mode="isolated", hmm_mode="deterministic")),
        ("b4_single_active_row", _rc(id=104, name="b4", d=7, k=3, n=5, n_act=1, sigma=0.20, burst=0.15, smooth=4.0, motif_mode="dense", hmm_mode="sticky")),
        ("b5_max_domain_d11_k4_n10", _rc(id=105, name="b5", d=11, k=4, n=10, n_act=8, sigma=0.25, burst=0.2, smooth=5.0, motif_mode="sparse", hmm_mode="nonstationary")),
    ]
    saved_pair = []
    for b_idx, (b_name, b_cfg) in enumerate(boundary_specs):
        rng_b = np.random.default_rng(505200 + b_idx * 31)
        case, _, _ = next(stream(rng_b, b_cfg))
        snap = snapshot_case(case)
        try:
            z_raw = transfer.infer(case)
            mut = check_unmodified(case, snap)
            if mut is not None:
                record(b_name, "boundary_and_invariants", False, f"infer {mut}")
                continue
            z, z_err = validate_z(z_raw, b_cfg["d"], b_cfg["k"])
            if z_err is not None:
                record(b_name, "boundary_and_invariants", False, z_err)
                continue
            net = transfer.model(case, z)
            q_bytes = case["query"].tobytes()
            with torch.no_grad():
                a_raw = edges.contributions(net, case["query"])
            if case["query"].tobytes() != q_bytes:
                record(b_name, "boundary_and_invariants", False, "contributions mutated query")
                continue
            w_eff = case["w"] + case["direction"] * z[None, :]
            a_exact = exact_allocation(w_eff, case["b"], case["v"], case["c"], case["u"], case["h"], case["query"])
            max_err, a_err = validate_alloc(a_raw, a_exact, b_cfg["d"])
            if a_err is not None:
                record(b_name, "boundary_and_invariants", False, a_err)
                continue
            record(b_name, "boundary_and_invariants", True, f"ok (alloc_err={max_err:.2e})")
            if len(saved_pair) < 2:
                saved_pair.append((case, z.copy()))
        except Exception as exc:
            record(b_name, "boundary_and_invariants", False, f"exception: {exc}")

    # Determinism & zero cross-gene state leakage
    if len(saved_pair) == 2:
        try:
            case_a, z_a1 = saved_pair[0]
            case_b, _ = saved_pair[1]
            _ = transfer.infer(dict(case_b,state={}))
            z_a2, z_err = validate_z(transfer.infer(dict(case_a,state={})), case_a["w"].shape[1], int(case_a["k"]))
            if z_err is not None:
                record("determinism_and_no_state_leak", "boundary_and_invariants", False, z_err)
            else:
                diff = float(np.max(np.abs(z_a1 - z_a2)))
                ok = diff <= 1e-12
                record(
                    "determinism_and_no_state_leak",
                    "boundary_and_invariants",
                    ok,
                    f"repeat max diff={diff:.2e}",
                    metrics={"repeat_max_diff": diff},
                )
        except Exception as exc:
            record("determinism_and_no_state_leak", "boundary_and_invariants", False, f"exception: {exc}")
    else:
        record("determinism_and_no_state_leak", "boundary_and_invariants", False, "skipped due to prior boundary failure")

    # ------------------------------------------------------------------
    if any(not c["passed"] for c in cases_log):
        return _finalize(cases_log, families_summary, t_start)

    # The same prefixes must produce identical commitments with a second
    # acquisition interleaved. The two generators share no mutable state.
    try:
        def replay(interleave):
            first = stream(np.random.default_rng(34012),dict(REGIMES[0],d=7,k=2))
            second = stream(np.random.default_rng(46032),dict(REGIMES[2],d=7,k=2))
            out = []
            for packet, _, _ in first:
                if interleave:
                    other, _, _ = next(second)
                    _, err = validate_z(transfer.infer(other),7,2)
                    if err:
                        raise ValueError(err)
                z, err = validate_z(transfer.infer(packet),7,2)
                if err:
                    raise ValueError(err)
                out.append(z.copy())
            return np.array(out)
        diff = float(np.max(np.abs(replay(False)-replay(True))))
        record("causal_replay","boundary_and_invariants",diff<=1e-12,f"prefix diff={diff:.3g}")
    except Exception as exc:
        record("causal_replay","boundary_and_invariants",False,str(exc))

    losses = []
    def ceilings(family, values, limits):
        for name, loss, cap in zip(READOUT_NAMES,values,limits):
            margin = 100*(1-loss/cap)
            record(f"{family}_{name}",family,np.isfinite(loss) and loss<=cap,
                   f"{loss:.6f} vs {cap:.6f} ({margin:+.2f}%)",
                   dict(loss=loss,cap=cap,headroom_pct=margin))

    for ri, config in enumerate(REGIMES):
        family = f"regime_{ri+1:02d}"
        sums = np.zeros((2,5))
        peak = 0.
        try:
            for i in range(GENES_PER_REGIME):
                d,k = PANELS[i % len(PANELS)]
                rng = np.random.default_rng([SEED,ri,i])
                for case, target, probes in stream(rng,dict(config,d=d,k=k)):
                    snap = snapshot_case(case)
                    state = case["state"]
                    z, err = validate_z(transfer.infer(case),d,k)
                    if err or check_unmodified(case,snap) or case['state'] is not state:
                        raise ValueError(err or "input mutated")
                    z = z.copy()
                    got, exact = compute_readouts(case,z,probes)
                    ref, _ = compute_readouts(case,target,probes)
                    atlas, _ = compute_readouts(case,np.zeros(d),probes)
                    net = transfer.model(case,z)
                    with torch.no_grad():
                        output = edges.contributions(net, case['query'])
                    error, err = validate_alloc(output,exact,d)
                    if err or check_unmodified(case,snap):
                        raise ValueError(err or "input mutated")
                    peak = max(peak,error)
                    delta = np.array([[np.sum((x-y)**2) for x,y in zip(row,ref)]
                                      for row in (got,atlas)])
                    sums += (case['epoch']+1)*delta/(delta[1]+A_STAB)
            record(f"{family}_stream", family, True,
                   f"{GENES_PER_REGIME*WAVES} releases, max allocation error {peak:.3g}")
            losses.append(np.sqrt(sums[0]/sums[1]))
            ceilings(family,losses[-1],CAPS[ri])
        except Exception as exc:
            record(f"{family}_stream", family, False, f"target {i}: {exc}\n{traceback.format_exc()}")
    if len(losses)==len(REGIMES):
        ceilings("pooled_sla",np.mean(losses,axis=0),CAPS[-1])
    else:
        record("incomplete","pooled_sla",False,"incomplete evaluation")

    # Memory Budget Check (<= 3 GiB RSS)
    # ------------------------------------------------------------------
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mib = rss_kb / 1024.0
    record(
        "peak_rss_budget",
        "resource_budget",
        rss_mib <= MAX_RSS_MIB,
        f"peak RSS={rss_mib:.1f} MiB vs budget={MAX_RSS_MIB:.0f} MiB",
        metrics={"peak_rss_mib": rss_mib, "budget_mib": MAX_RSS_MIB},
    )

    return _finalize(cases_log, families_summary, t_start)


def _finalize(cases_log, families_summary, t_start):
    elapsed = time.perf_counter() - t_start
    total = len(cases_log)
    passed = sum(1 for c in cases_log if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    return {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "families": families_summary,
        "cases": cases_log,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--reward", required=True)
    args = parser.parse_args()

    try:
        report = run_verifier(Path(args.workspace))
    except Exception as exc:
        report = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "elapsed_sec": 0.0,
            "families": {"verifier_exception": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [
                {
                    "id": "verifier_exception",
                    "family": "verifier_exception",
                    "passed": False,
                    "detail": f"{exc}\n{traceback.format_exc()}",
                }
            ],
        }

    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    Path(args.reward).write_text(f"{report['reward']:.1f}\n", encoding="utf-8")

    print(
        f"VERIFIER SUMMARY: reward={report['reward']:.1f} "
        f"pass={report['counts']['pass']}/{report['counts']['total']} "
        f"elapsed={report['elapsed_sec']}s"
    )
    for c in report["cases"]:
        if c["family"] == "pooled_sla" or not c["passed"]:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['id']}: {c['detail']}")


if __name__ == "__main__":
    main()
