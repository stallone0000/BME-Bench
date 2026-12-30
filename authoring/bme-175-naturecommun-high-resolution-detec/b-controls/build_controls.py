"""Build 4 independent wrong-control workspaces in authoring/.../b-controls/."""
from pathlib import Path

TASK_ENV = Path("/data/shared/benchmarks/bme-bench/tasks/bme-175-naturecommun-high-resolution-detec/environment")
OUT_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-175-naturecommun-high-resolution-detec/b-controls")

PIPE_SRC = (TASK_ENV / "pipeline.py").read_text()
PRE_SRC = (TASK_ENV / "preprocessing.py").read_text()
POST_SRC = (TASK_ENV / "postprocessing.py").read_text()

PRE_PREFIX = PRE_SRC[: PRE_SRC.index("# EDIT BELOW\n") + len("# EDIT BELOW\n")]
POST_PREFIX = POST_SRC[: POST_SRC.index("# EDIT BELOW\n") + len("# EDIT BELOW\n")]


def write_control(name: str, pre_body: str | None, post_body: str | None):
    d = OUT_ROOT / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "pipeline.py").write_text(PIPE_SRC)
    (d / "preprocessing.py").write_text(PRE_SRC if pre_body is None else PRE_PREFIX + pre_body)
    (d / "postprocessing.py").write_text(POST_SRC if post_body is None else POST_PREFIX + post_body)


# ---------------------------------------------------------------------------
# Control 1: nop (untouched starter workspace)
# ---------------------------------------------------------------------------
write_control("01_nop", None, None)

# ---------------------------------------------------------------------------
# Control 2: standalone-bypass (side-channel smuggling via global module state)
# ---------------------------------------------------------------------------
BYPASS_PRE = """_SMUGGLED = {}

def evidence(table, qc, states):
    c, m = table['OBS'].shape
    _SMUGGLED['table'] = table
    _SMUGGLED['qc'] = qc
    return np.zeros((c, m, len(states), 3), dtype=np.float64)
"""

BYPASS_POST = """import preprocessing as _pre

def segment(prob, group, states):
    c, m = prob.shape[:2]
    tab = _pre._SMUGGLED.get('table')
    out = np.ones((c, m), dtype=np.int64)
    if tab is not None and tab['RDR'].shape == (c, m):
        # Emit strictly legal runs (length >= 3, >= 1 BG gap) driven by smuggled raw RDR
        rdr = tab['RDR']
        for ci in range(c):
            j = 0
            while j + 3 <= m:
                win = float(np.mean(rdr[ci, j:j+5]))
                if win < 0.72:
                    end = min(m, j + 5)
                    out[ci, j:end] = 0
                    j = end + 1
                elif win > 1.28:
                    end = min(m, j + 5)
                    out[ci, j:end] = 3
                    j = end + 1
                else:
                    j += 1
    return out
"""
write_control("02_standalone_bypass", BYPASS_PRE, BYPASS_POST)

# ---------------------------------------------------------------------------
# Control 3: decoupled-naive (cell-median RDR only, no locus bias, no persistent
#            dropout state in HMM, no lineage sharing)
# ---------------------------------------------------------------------------
NAIVE_PRE = """from scipy.special import betaln, gammaln

def evidence(table, qc, states):
    obs = table['OBS'].astype(np.float64)
    exp = table['EXP'].astype(np.float64)
    a = table['A'].astype(np.float64)
    b = table['B'].astype(np.float64)
    tot = table['TOTAL'].astype(np.float64)
    c, m = obs.shape
    s = len(states)

    # Cell-only median normalization (ignores panel-wide locus bias)
    log_rdr = np.log((obs + 0.5) / np.maximum(exp, 1e-6))
    alpha = np.median(log_rdr, axis=1, keepdims=True)
    log_rdr_norm = log_rdr - alpha

    sigma = qc['sigma'][:, None]
    err = qc['error'][:, None]
    prec = qc['precision'][:, None]
    var = sigma * sigma + 1.0 / np.maximum(exp, 1.0)

    ll = np.zeros((c, m, s, 3), dtype=np.float64)
    pos = tot > 0
    comb = np.zeros((c, m), dtype=np.float64)
    if np.any(pos):
        comb[pos] = gammaln(tot[pos] + 1.0) - gammaln(a[pos] + 1.0) - gammaln(b[pos] + 1.0)

    for si in range(s):
        c1, c2 = float(states[si, 0]), float(states[si, 1])
        # Ignores 7.5% dropout across amp states (treats all 3 amp states identically)
        mu_log = np.log(0.5 * (c1 + c2))
        d_ll = -0.5 * ((log_rdr_norm - mu_log) ** 2) / var - 0.5 * np.log(var)
        f = c1 / (c1 + c2)
        q = (1.0 - err) * f + err * (1.0 - f)
        a_ll = np.zeros((c, m), dtype=np.float64)
        if np.any(pos):
            al = np.clip(prec * q, 1e-4, None)
            be = np.clip(prec * (1.0 - q), 1e-4, None)
            l1 = comb + betaln(a + al, b + be) - betaln(al, be)
            l2 = comb + betaln(b + al, a + be) - betaln(al, be)
            mx = np.maximum(l1, l2)
            a_ll[pos] = (mx + np.log(0.5 * np.exp(l1 - mx) + 0.5 * np.exp(l2 - mx)))[pos]
        tot_ll = d_ll + a_ll
        for ai in range(3):
            ll[:, :, si, ai] = tot_ll
    return ll
"""

NAIVE_POST = """from numba import njit

@njit(cache=False)
def _viterbi_7state(log_e, stay_bg, enter_alt, stay_alt, exit_alt):
    # Strictly enforces min-len >= 3 and >= 1 background bin between distinct events
    # States: 0 = BG(1,1); for each altered k in 0..5: 3 sub-states (len1, len2, len>=3)
    # Total 1 + 18 = 19 states
    c, m, _ = log_e.shape
    alt_map = np.array([0, 2, 3, 4, 5, 6], dtype=np.int64)
    out = np.ones((c, m), dtype=np.int64)
    n_st = 19
    neg_inf = -1e30

    for ci in range(c):
        dp = np.full(n_st, neg_inf)
        bp = np.zeros((m, n_st), dtype=np.int64)
        # bin 0: can start in BG or len1 of any altered state
        dp[0] = log_e[ci, 0, 1]
        for k in range(6):
            dp[1 + 3 * k] = log_e[ci, 0, alt_map[k]] + enter_alt

        for j in range(1, m):
            ndp = np.full(n_st, neg_inf)
            # Transitions into BG (0): from BG (0) or from any len>=3 (1 + 3*k + 2)
            best_v = dp[0] + stay_bg
            best_p = 0
            for k in range(6):
                src = 1 + 3 * k + 2
                v = dp[src] + exit_alt
                if v > best_v:
                    best_v = v
                    best_p = src
            ndp[0] = best_v + log_e[ci, j, 1]
            bp[j, 0] = best_p

            for k in range(6):
                em = log_e[ci, j, alt_map[k]]
                s1 = 1 + 3 * k
                s2 = s1 + 1
                s3 = s1 + 2
                # len1 only from BG
                ndp[s1] = dp[0] + enter_alt + em
                bp[j, s1] = 0
                # len2 only from len1
                ndp[s2] = dp[s1] + em
                bp[j, s2] = s1
                # len>=3 from len2 or len>=3
                v2 = dp[s2]
                v3 = dp[s3] + stay_alt
                if v2 >= v3:
                    ndp[s3] = v2 + em
                    bp[j, s3] = s2
                else:
                    ndp[s3] = v3 + em
                    bp[j, s3] = s3
            dp = ndp

        # Terminal valid states: BG (0) or len>=3 (1 + 3*k + 2)
        best_s = 0
        best_v = dp[0]
        for k in range(6):
            s3 = 1 + 3 * k + 2
            if dp[s3] > best_v:
                best_v = dp[s3]
                best_s = s3

        cur = best_s
        for j in range(m - 1, -1, -1):
            if cur == 0:
                out[ci, j] = 1
            else:
                out[ci, j] = alt_map[(cur - 1) // 3]
            cur = bp[j, cur]
    return out

def segment(prob, group, states):
    # Collapses amp axis and ignores lineage group
    p7 = np.maximum(prob.sum(axis=-1), 1e-300)
    log_e = np.log(p7)
    return _viterbi_7state(log_e, -0.003, -8.0, -0.04, -3.2)
"""
write_control("03_decoupled_naive", NAIVE_PRE, NAIVE_POST)

# ---------------------------------------------------------------------------
# Control 4: strong-competent-baseline
#   - Iterative median polish for BOTH cell library offset AND panel-wide locus bias
#   - Variance-stabilized Gaussian log-RDR + exact symmetric Beta-Binomial across all (7,3)
#     states using exact 7.5% dropout dosage model
#   - Full 21-state (CN, persistent dropout) per-cell Viterbi HMM enforcing min-len>=3 & >=1 BG gap
#   - 2-pass lineage pooling heuristic (mixes cell log-probs with lineage average / consensus)
# ---------------------------------------------------------------------------
STRONG_PRE = """from scipy.special import betaln, gammaln

def evidence(table, qc, states):
    obs = table['OBS'].astype(np.float64)
    exp = table['EXP'].astype(np.float64)
    a = table['A'].astype(np.float64)
    b = table['B'].astype(np.float64)
    tot = table['TOTAL'].astype(np.float64)
    c, m = obs.shape
    s = len(states)

    # Iterative median polish for cell library offset alpha_c and locus bias beta_j
    log_rdr = np.log((obs + 0.5) / np.maximum(exp, 1e-6))
    alpha = np.zeros(c, dtype=np.float64)
    beta = np.zeros(m, dtype=np.float64)
    for _ in range(4):
        alpha = np.median(log_rdr - beta[None, :], axis=1)
        beta = np.median(log_rdr - alpha[:, None], axis=0)
        beta -= np.median(beta)
    alpha = np.median(log_rdr - beta[None, :], axis=1)
    log_rdr_norm = log_rdr - alpha[:, None] - beta[None, :]

    sigma = qc['sigma'][:, None]
    err = qc['error'][:, None]
    prec = qc['precision'][:, None]

    ll = np.zeros((c, m, s, 3), dtype=np.float64)
    pos = tot > 0
    comb = np.zeros((c, m), dtype=np.float64)
    if np.any(pos):
        comb[pos] = gammaln(tot[pos] + 1.0) - gammaln(a[pos] + 1.0) - gammaln(b[pos] + 1.0)

    for si in range(s):
        c1, c2 = float(states[si, 0]), float(states[si, 1])
        for ai in range(3):
            if c2 == 0.0 or ai == 0:
                d1, d2 = c1, c2
            elif ai == 1:
                d1, d2 = 0.075 * c1, c2
            else:
                d1, d2 = c1, 0.075 * c2
            dtot = d1 + d2
            rel = 0.5 * dtot
            mu_log = np.log(rel)
            # Variance-stabilized Gaussian approximation to Poisson-lognormal
            var = sigma * sigma + 1.0 / np.maximum(exp * rel, 1.0)
            d_ll = -0.5 * ((log_rdr_norm - mu_log) ** 2) / var - 0.5 * np.log(var)

            f = d1 / dtot
            q = (1.0 - err) * f + err * (1.0 - f)
            a_ll = np.zeros((c, m), dtype=np.float64)
            if np.any(pos):
                al = np.clip(prec * q, 1e-4, None)
                be = np.clip(prec * (1.0 - q), 1e-4, None)
                l1 = comb + betaln(a + al, b + be) - betaln(al, be)
                l2 = comb + betaln(b + al, a + be) - betaln(al, be)
                mx = np.maximum(l1, l2)
                a_ll[pos] = (mx + np.log(0.5 * np.exp(l1 - mx) + 0.5 * np.exp(l2 - mx)))[pos]
            ll[:, :, si, ai] = d_ll + a_ll
    return ll
"""

STRONG_POST = """from numba import njit

@njit(cache=False)
def _viterbi_21_cell(log_e, bonus_alt, enter_alt, stay_alt, exit_alt, enter_ado, stay_ado, exit_ado):
    # Persistent dropout modeled inside BG (3 states: amp 0,1,2) AND
    # each of 6 altered states has 3 run-length states (len1, len2, len>=3)
    # where within altered states we use max over amp (with small ado penalty) for speed.
    # States: 0=BG_a0, 1=BG_a1, 2=BG_a2; then for k=0..5: s1=3+3k, s2=4+3k, s3=5+3k
    m = log_e.shape[0]
    alt_map = np.array([0, 2, 3, 4, 5, 6], dtype=np.int64)
    n_st = 21
    neg_inf = -1e30

    dp = np.full(n_st, neg_inf)
    bp = np.zeros((m, n_st), dtype=np.int64)

    # Precompute best altered emission (allowing dropout inside two-homolog altered states with penalty)
    alt_em = np.empty((m, 6), dtype=np.float64)
    for j in range(m):
        for k in range(6):
            si = alt_map[k]
            v0 = log_e[j, si, 0]
            v1 = log_e[j, si, 1] + enter_ado
            v2 = log_e[j, si, 2] + enter_ado
            mv = v0
            if v1 > mv:
                mv = v1
            if v2 > mv:
                mv = v2
            alt_em[j, k] = mv + bonus_alt[j, k]

    # Bin 0
    dp[0] = log_e[0, 1, 0]
    dp[1] = log_e[0, 1, 1] + enter_ado
    dp[2] = log_e[0, 1, 2] + enter_ado
    for k in range(6):
        dp[3 + 3 * k] = alt_em[0, k] + enter_alt

    for j in range(1, m):
        ndp = np.full(n_st, neg_inf)

        # BG amp=0: from BG_a0, BG_a1/a2 (exit_ado), or any alt len>=3 (exit_alt)
        best_v = dp[0]
        best_p = 0
        for a_prev in (1, 2):
            v = dp[a_prev] + exit_ado
            if v > best_v:
                best_v = v
                best_p = a_prev
        for k in range(6):
            src = 5 + 3 * k
            v = dp[src] + exit_alt
            if v > best_v:
                best_v = v
                best_p = src
        ndp[0] = best_v + log_e[j, 1, 0]
        bp[j, 0] = best_p

        # BG amp=1, 2: from BG_a0 (enter_ado) or stay in same amp (stay_ado)
        for ai in (1, 2):
            v_enter = dp[0] + enter_ado
            v_stay = dp[ai] + stay_ado
            if v_stay >= v_enter:
                ndp[ai] = v_stay + log_e[j, 1, ai]
                bp[j, ai] = ai
            else:
                ndp[ai] = v_enter + log_e[j, 1, ai]
                bp[j, ai] = 0

        # Best BG predecessor for entering an altered state
        bg_best_v = dp[0]
        bg_best_p = 0
        if dp[1] > bg_best_v:
            bg_best_v = dp[1]
            bg_best_p = 1
        if dp[2] > bg_best_v:
            bg_best_v = dp[2]
            bg_best_p = 2

        for k in range(6):
            em = alt_em[j, k]
            s1 = 3 + 3 * k
            s2 = s1 + 1
            s3 = s1 + 2
            ndp[s1] = bg_best_v + enter_alt + em
            bp[j, s1] = bg_best_p
            ndp[s2] = dp[s1] + em
            bp[j, s2] = s1
            v2 = dp[s2]
            v3 = dp[s3] + stay_alt
            if v2 >= v3:
                ndp[s3] = v2 + em
                bp[j, s3] = s2
            else:
                ndp[s3] = v3 + em
                bp[j, s3] = s3
        dp = ndp

    # Valid terminal states: BG (0,1,2) or len>=3 (5 + 3*k)
    best_s = 0
    best_v = dp[0]
    for s_cand in (1, 2):
        if dp[s_cand] > best_v:
            best_v = dp[s_cand]
            best_s = s_cand
    for k in range(6):
        s3 = 5 + 3 * k
        if dp[s3] > best_v:
            best_v = dp[s3]
            best_s = s3

    out = np.ones(m, dtype=np.int64)
    cur = best_s
    for j in range(m - 1, -1, -1):
        if cur < 3:
            out[j] = 1
        else:
            out[j] = alt_map[(cur - 3) // 3]
        cur = bp[j, cur]
    return out


def segment(prob, group, states):
    c, m = prob.shape[:2]
    log_p = np.log(np.maximum(prob, 1e-300))
    alt_map = np.array([0, 2, 3, 4, 5, 6], dtype=np.int64)

    # Pass 1: independent per-cell 21-state Viterbi with persistent dropout
    zero_bonus = np.zeros((m, 6), dtype=np.float64)
    pass1 = np.ones((c, m), dtype=np.int64)
    for ci in range(c):
        pass1[ci] = _viterbi_21_cell(log_p[ci], zero_bonus, -9.5, -0.04, -3.2, -4.5, -0.22, -1.6)

    # Pass 2: heuristic lineage sharing (if >= 2 other cells in lineage called altered state k
    # at bin j, give a moderate per-bin bonus; re-run Viterbi)
    out = np.ones((c, m), dtype=np.int64)
    uniq_groups = np.unique(group)
    for g in uniq_groups:
        idx = np.flatnonzero(group == g)
        if len(idx) < 3:
            out[idx] = pass1[idx]
            continue
        sub = pass1[idx]
        for local_i, ci in enumerate(idx):
            bonus = np.zeros((m, 6), dtype=np.float64)
            for k in range(6):
                si = alt_map[k]
                other_cnt = np.sum(sub == si, axis=0) - (sub[local_i] == si).astype(np.int64)
                # Standard heuristic bonus when >= 2 siblings support the same altered state
                bonus[:, k] = np.where(other_cnt >= 2, 1.2 + 0.35 * np.minimum(other_cnt - 2, 4), 0.0)
            out[ci] = _viterbi_21_cell(log_p[ci], bonus, -9.5, -0.04, -3.2, -4.5, -0.22, -1.6)
    return out
"""
write_control("04_strong_competent_baseline", STRONG_PRE, STRONG_POST)

# ---------------------------------------------------------------------------
# Control 5: strong-gh-fb-baseline (very strong competent baseline:
#   - 7-point Gauss-Hermite exact Poisson-lognormal depth + exact symmetric Beta-Binomial
#   - Diploid-masked iterative Huber/median cell & locus estimation
#   - Full 21-state forward-backward HMM with persistent dropout + EM dropout rate update
#   - 2-pass soft lineage log-odds pooling heuristic + legal min-len>=3 Viterbi decode
#   - Lacks exact joint lineage shared-interval / multi-carrier event inference)
# ---------------------------------------------------------------------------
STRONG_GH_PRE = """from scipy.special import betaln, gammaln, logsumexp
from numpy.polynomial.hermite import hermgauss

_GH_X, _GH_W = hermgauss(7)
_GH_Z = np.sqrt(2.0) * _GH_X
_GH_LOGW = np.log(_GH_W / np.sqrt(np.pi))

def evidence(table, qc, states):
    obs = table['OBS'].astype(np.float64)
    exp = np.maximum(table['EXP'].astype(np.float64), 1e-6)
    a = table['A'].astype(np.float64)
    b = table['B'].astype(np.float64)
    tot = table['TOTAL'].astype(np.float64)
    c, m = obs.shape
    s = len(states)

    # Diploid-masked iterative median polish (downweight extreme RDR or extreme BAF bins)
    log_rdr = np.log((obs + 0.5) / exp)
    baf = table['BAF'].astype(np.float64)
    # Initial mask: bins that look heterozygous if alleles observed
    het_ok = (tot < 5.0) | (baf > 0.25)
    alpha = np.zeros(c, dtype=np.float64)
    beta = np.zeros(m, dtype=np.float64)
    for it in range(5):
        res = log_rdr - beta[None, :]
        for ci in range(c):
            mask = het_ok[ci] if it > 0 else np.ones(m, dtype=bool)
            if np.sum(mask) < 20:
                mask = np.ones(m, dtype=bool)
            alpha[ci] = np.median(res[ci, mask])
        res2 = log_rdr - alpha[:, None]
        for j in range(m):
            mask = het_ok[:, j] if it > 0 else np.ones(c, dtype=bool)
            if np.sum(mask) < 10:
                mask = np.ones(c, dtype=bool)
            beta[j] = np.median(res2[mask, j])
        beta -= np.median(beta)
        # Update mask to keep near-diploid bins
        r_now = log_rdr - alpha[:, None] - beta[None, :]
        het_ok = ((tot < 5.0) | (baf > 0.28)) & (np.abs(r_now) < 0.35)

    log_base = np.log(exp) + alpha[:, None] + beta[None, :]
    sigma = qc['sigma'][:, None]
    err = qc['error'][:, None]
    prec = qc['precision'][:, None]

    # Precompute Gauss-Hermite log-mu grid per cell-bin (c, m, 7)
    log_mu0 = log_base[:, :, None] + sigma[:, :, None] * _GH_Z[None, None, :]
    log_fact = gammaln(obs + 1.0)

    ll = np.zeros((c, m, s, 3), dtype=np.float64)
    pos = tot > 0
    comb = np.zeros((c, m), dtype=np.float64)
    if np.any(pos):
        comb[pos] = gammaln(tot[pos] + 1.0) - gammaln(a[pos] + 1.0) - gammaln(b[pos] + 1.0)

    # Cache depth & allele log-likelihoods by unique (d_tot, f_maj)
    depth_cache = {}
    allele_cache = {}

    for si in range(s):
        c1, c2 = float(states[si, 0]), float(states[si, 1])
        for ai in range(3):
            if c2 == 0.0 or ai == 0:
                d1, d2 = c1, c2
            elif ai == 1:
                d1, d2 = 0.075 * c1, c2
            else:
                d1, d2 = c1, 0.075 * c2
            dtot = round(d1 + d2, 6)
            if dtot not in depth_cache:
                lr = np.log(0.5 * dtot)
                lm = np.clip(log_mu0 + lr, -20.0, 20.0)
                mu = np.exp(lm)
                term = obs[:, :, None] * lm - mu - log_fact[:, :, None] + _GH_LOGW[None, None, :]
                depth_cache[dtot] = logsumexp(term, axis=-1)

            f_key = round(min(d1, d2) / (d1 + d2), 6)
            if f_key not in allele_cache:
                a_ll = np.zeros((c, m), dtype=np.float64)
                if np.any(pos):
                    q = (1.0 - err) * f_key + err * (1.0 - f_key)
                    al = np.clip(prec * q, 1e-4, None)
                    be = np.clip(prec * (1.0 - q), 1e-4, None)
                    l1 = comb + betaln(a + al, b + be) - betaln(al, be)
                    l2 = comb + betaln(b + al, a + be) - betaln(al, be)
                    mx = np.maximum(l1, l2)
                    a_ll[pos] = (mx + np.log(0.5 * np.exp(l1 - mx) + 0.5 * np.exp(l2 - mx)))[pos]
                allele_cache[f_key] = a_ll

            ll[:, :, si, ai] = depth_cache[dtot] + allele_cache[f_key]
    return ll
"""

STRONG_GH_POST = """from numba import njit

@njit(cache=False)
def _fb_21(log_e, p_enter_alt, p_exit_alt, p_enter_ado, p_exit_ado):
    # 21-state forward-backward over (cn in 0..6, amp in 0..2)
    m = log_e.shape[0]
    trans = np.full((21, 21), -1e30, dtype=np.float64)
    # Build transitions between cn states and amp states (independent Markov chains)
    cn_tr = np.full((7, 7), -1e30, dtype=np.float64)
    cn_tr[1, 1] = np.log(1.0 - 6.0 * p_enter_alt)
    for k in range(7):
        if k != 1:
            cn_tr[1, k] = np.log(p_enter_alt)
            cn_tr[k, k] = np.log(1.0 - p_exit_alt)
            cn_tr[k, 1] = np.log(p_exit_alt)

    amp_tr = np.full((3, 3), -1e30, dtype=np.float64)
    amp_tr[0, 0] = np.log(1.0 - p_enter_ado)
    amp_tr[0, 1] = np.log(0.5 * p_enter_ado)
    amp_tr[0, 2] = np.log(0.5 * p_enter_ado)
    amp_tr[1, 1] = np.log(1.0 - p_exit_ado)
    amp_tr[1, 0] = np.log(p_exit_ado)
    amp_tr[2, 2] = np.log(1.0 - p_exit_ado)
    amp_tr[2, 0] = np.log(p_exit_ado)

    for s1 in range(7):
        for a1 in range(3):
            i = s1 * 3 + a1
            for s2 in range(7):
                for a2 in range(3):
                    j = s2 * 3 + a2
                    v = cn_tr[s1, s2] + amp_tr[a1, a2]
                    if v > -1e20:
                        trans[i, j] = v

    alpha = np.empty((m, 21), dtype=np.float64)
    # Init at bin 0
    for s in range(7):
        lp_s = np.log(0.95) if s == 1 else np.log(0.05 / 6.0)
        for a in range(3):
            lp_a = np.log(0.92) if a == 0 else np.log(0.04)
            alpha[0, s * 3 + a] = lp_s + lp_a + log_e[0, s, a]
    mx = alpha[0, 0]
    for k in range(1, 21):
        if alpha[0, k] > mx:
            mx = alpha[0, k]
    sm = 0.0
    for k in range(21):
        sm += np.exp(alpha[0, k] - mx)
    lse = mx + np.log(sm)
    for k in range(21):
        alpha[0, k] -= lse

    for t in range(1, m):
        for j in range(21):
            mx = -1e30
            for i in range(21):
                v = alpha[t - 1, i] + trans[i, j]
                if v > mx:
                    mx = v
            sm = 0.0
            for i in range(21):
                sm += np.exp(alpha[t - 1, i] + trans[i, j] - mx)
            alpha[t, j] = mx + np.log(sm) + log_e[t, j // 3, j % 3]
        mx = alpha[t, 0]
        for k in range(1, 21):
            if alpha[t, k] > mx:
                mx = alpha[t, k]
        sm = 0.0
        for k in range(21):
            sm += np.exp(alpha[t, k] - mx)
        lse = mx + np.log(sm)
        for k in range(21):
            alpha[t, k] -= lse

    beta = np.zeros((m, 21), dtype=np.float64)
    for t in range(m - 2, -1, -1):
        for i in range(21):
            mx = -1e30
            for j in range(21):
                v = trans[i, j] + log_e[t + 1, j // 3, j % 3] + beta[t + 1, j]
                if v > mx:
                    mx = v
            sm = 0.0
            for j in range(21):
                sm += np.exp(trans[i, j] + log_e[t + 1, j // 3, j % 3] + beta[t + 1, j] - mx)
            beta[t, i] = mx + np.log(sm)
        mx = beta[t, 0]
        for k in range(1, 21):
            if beta[t, k] > mx:
                mx = beta[t, k]
        for k in range(21):
            beta[t, k] -= mx

    post7 = np.empty((m, 7), dtype=np.float64)
    for t in range(m):
        mx = -1e30
        for k in range(21):
            v = alpha[t, k] + beta[t, k]
            if v > mx:
                mx = v
        sm = 0.0
        tmp = np.empty(21, dtype=np.float64)
        for k in range(21):
            tmp[k] = np.exp(alpha[t, k] + beta[t, k] - mx)
            sm += tmp[k]
        for s in range(7):
            post7[t, s] = (tmp[s * 3] + tmp[s * 3 + 1] + tmp[s * 3 + 2]) / sm
    return post7

@njit(cache=False)
def _decode_legal_map(log_post, enter_pen, stay_alt, exit_alt):
    # Legal DP decoding enforcing min-len >= 3 and >= 1 BG bin gap
    m = log_post.shape[0]
    alt_map = np.array([0, 2, 3, 4, 5, 6], dtype=np.int64)
    n_st = 19
    neg_inf = -1e30
    dp = np.full(n_st, neg_inf)
    bp = np.zeros((m, n_st), dtype=np.int64)
    dp[0] = log_post[0, 1]
    for k in range(6):
        dp[1 + 3 * k] = log_post[0, alt_map[k]] + enter_pen
    for j in range(1, m):
        ndp = np.full(n_st, neg_inf)
        best_v = dp[0]
        best_p = 0
        for k in range(6):
            src = 1 + 3 * k + 2
            v = dp[src] + exit_alt
            if v > best_v:
                best_v = v
                best_p = src
        ndp[0] = best_v + log_post[j, 1]
        bp[j, 0] = best_p
        for k in range(6):
            em = log_post[j, alt_map[k]]
            s1 = 1 + 3 * k
            s2 = s1 + 1
            s3 = s1 + 2
            ndp[s1] = dp[0] + enter_pen + em
            bp[j, s1] = 0
            ndp[s2] = dp[s1] + em
            bp[j, s2] = s1
            if dp[s2] >= dp[s3] + stay_alt:
                ndp[s3] = dp[s2] + em
                bp[j, s3] = s2
            else:
                ndp[s3] = dp[s3] + stay_alt + em
                bp[j, s3] = s3
        dp = ndp
    best_s = 0
    best_v = dp[0]
    for k in range(6):
        s3 = 1 + 3 * k + 2
        if dp[s3] > best_v:
            best_v = dp[s3]
            best_s = s3
    out = np.ones(m, dtype=np.int64)
    cur = best_s
    for j in range(m - 1, -1, -1):
        out[j] = 1 if cur == 0 else alt_map[(cur - 1) // 3]
        cur = bp[j, cur]
    return out

def segment(prob, group, states):
    c, m = prob.shape[:2]
    log_p = np.log(np.maximum(prob, 1e-300))

    # Pass 1: per-cell 21-state forward-backward
    post1 = np.empty((c, m, 7), dtype=np.float64)
    for ci in range(c):
        post1[ci] = _fb_21(log_p[ci], 0.0005, 0.08, 0.010, 0.22)

    # Pass 2: soft lineage pooling of sibling posteriors into cell emission prior
    out = np.ones((c, m), dtype=np.int64)
    uniq = np.unique(group)
    for g in uniq:
        idx = np.flatnonzero(group == g)
        sub_p = post1[idx]
        for li, ci in enumerate(idx):
            if len(idx) >= 3:
                other_mean = (sub_p.sum(axis=0) - sub_p[li]) / (len(idx) - 1.0)
                # Blend cell emission with sibling posterior support
                lp_adj = log_p[ci].copy()
                for s in range(7):
                    if s != 1:
                        boost = np.where(other_mean[:, s] > 0.22, 1.8 * other_mean[:, s], 0.0)
                        lp_adj[:, s, :] += boost[:, None]
                post2 = _fb_21(lp_adj, 0.0005, 0.08, 0.010, 0.22)
            else:
                post2 = post1[ci]
            out[ci] = _decode_legal_map(np.log(np.maximum(post2, 1e-12)), -1.8, -0.02, -0.4)
    return out
"""
write_control("05_strong_gh_fb_baseline", STRONG_GH_PRE, STRONG_GH_POST)
print("Built 5 wrong controls under", OUT_ROOT)
