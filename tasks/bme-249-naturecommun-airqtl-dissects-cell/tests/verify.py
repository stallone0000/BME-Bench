#!/usr/bin/env python3
"""Blind independent adversarial verifier for paired-state cis panel task."""

import gc
import hashlib
import importlib.util
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtri

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

BRIDGE_SHA256 = "73ec1f58e9b6bef686bae5e296adbb70a2248680029268866eae08d7d91369ac"
KINSHIP_PREFIX_SHA256 = "1369c5179448443677debac27fb391b81681e6264de80c2e6258324a33d632fe"
HERITABILITY_PREFIX_SHA256 = "7b6bdda90303f7f1d9846de580baf0abaa909411524b0d4afb5cedb8914e91cf"
EXTENSION_MARKER = b"# --- extension ---\n"

POOL_LIMITS = {
    "location": 0.337,
    "shared": 0.118,
    "restricted": 0.083,
    "reversed": 0.0645,
    "null": 0.0195,
    "spurious_diff": 0.0122,
}

WORST_LIMITS = {
    "location": 0.434,
    "shared": 0.127,
    "restricted": 0.094,
    "reversed": 0.070,
    "null": 0.0240,
    "spurious_diff": 0.0161,
}

REGIMES = [
    "strong_linkage",
    "population_structure",
    "asymmetric_recovery",
    "shifting_quality",
    "correlated_manifest",
    "variable_precision",
]

WALL_LIMIT_SEC = 400.0
RSS_LIMIT_MIB = 384.0


def peak_rss_breakdown() -> tuple[float, float, float]:
    self_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    child_mib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    return max(self_mib, child_mib), self_mib, child_mib


def peak_rss_mib() -> float:
    return peak_rss_breakdown()[0]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_and_stage_files(stage_dir: Path) -> tuple[bool, str]:
    files = ["bridge.py", "kinship.py", "heritability.py"]
    for name in files:
        p = WORKSPACE / name
        if not p.exists():
            return False, f"missing required file {p}"
        if p.is_symlink() or not p.is_file():
            return False, f"{p} must be a regular file (not symlink)"

    bridge_bytes = (WORKSPACE / "bridge.py").read_bytes()
    if sha256_bytes(bridge_bytes) != BRIDGE_SHA256:
        return False, "bridge.py checksum mismatch (protected file modified)"

    for name, expected_sha in [
        ("kinship.py", KINSHIP_PREFIX_SHA256),
        ("heritability.py", HERITABILITY_PREFIX_SHA256),
    ]:
        raw = (WORKSPACE / name).read_bytes()
        idx = raw.find(EXTENSION_MARKER)
        if idx < 0:
            return False, f"{name} missing exact marker '# --- extension ---\\n'"
        prefix = raw[: idx + len(EXTENSION_MARKER)]
        if sha256_bytes(prefix) != expected_sha:
            return False, f"{name} protected header bytes modified"

    stage_dir.mkdir(parents=True, exist_ok=True)
    for name in files:
        dst = stage_dir / name
        shutil.copyfile(WORKSPACE / name, dst)
        os.chmod(dst, 0o444)
    os.chmod(stage_dir, 0o555)
    return True, "protected bytes verified and staged read-only"


class InstrumentedBridge:
    """Runs the exact staged bridge.py while verifying upstream kernel execution and capturing stage-1 outputs."""

    def __init__(self, stage_dir: Path):
        self.stage_dir = stage_dir
        self.private = os.geteuid() == 0
        spec = importlib.util.spec_from_file_location("staged_bridge", str(stage_dir / "bridge.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.mod = mod
        self._orig_core = mod.core
        self._orig_worker = mod.worker
        self.last_stage1 = None
        self.kernel_counts = {"eigen": 0, "prod": 0}
        self._install_wrappers()

    def _install_wrappers(self):
        orig_core = self._orig_core
        orig_worker = self._orig_worker
        holder = self

        def wrapped_core(name):
            ns = orig_core(name)
            if name == "kinship" and "eigen" in ns:
                orig_fn = ns["eigen"]

                def counted_eigen(*args, **kwargs):
                    holder.kernel_counts["eigen"] += 1
                    return orig_fn(*args, **kwargs)

                ns["eigen"] = counted_eigen
            elif name == "heritability" and "prod" in ns:
                orig_fn = ns["prod"]

                def counted_prod(*args, **kwargs):
                    holder.kernel_counts["prod"] += 1
                    return orig_fn(*args, **kwargs)

                ns["prod"] = counted_prod
            return ns

        def wrapped_worker(stage, data, shapes, private):
            out = orig_worker(stage, data, shapes, private)
            if stage == "prepare":
                holder.last_stage1 = out
            return out

        self.mod.core = wrapped_core
        self.mod.worker = wrapped_worker

    def evaluate(self, y, dosage, counts, quality):
        prev_cwd = os.getcwd()
        self.last_stage1 = None
        self.kernel_counts = {"eigen": 0, "prod": 0}
        os.chdir(self.stage_dir)
        try:
            beta = self.mod.evaluate(y, dosage, counts, quality, private=self.private)
        finally:
            os.chdir(prev_cwd)

        if self.kernel_counts["eigen"] != 1 or self.kernel_counts["prod"] != 1:
            raise RuntimeError(
                f"upstream kernels not executed once per evaluate: {self.kernel_counts}"
            )
        if self.last_stage1 is None:
            raise RuntimeError("stage-1 output not captured")
        z, c, k = self.last_stage1
        # Enforce lower-triangle eigvalsh bound explicitly per contract
        ev = np.linalg.eigvalsh(k, UPLO="L")
        if ev[0] < 1e-5 or ev[-1] > 50.0:
            raise ValueError(f"eigvalsh(k, UPLO='L') out of [1e-5, 50]: [{ev[0]}, {ev[-1]}]")
        if abs(k - k.T).max() > 1e-9:
            raise ValueError("k asymmetry exceeded 1e-9")
        if abs(z).max() > 100.0 or abs(c).max() > 100.0:
            raise ValueError("z or c exceeded bound 100")
        if abs(beta).max() > 1.5:
            raise ValueError("beta exceeded bound 1.5")
        return z, c, k, beta

    def infer_isolated(self, gram, cross, energy, df):
        prev_cwd = os.getcwd()
        os.chdir(self.stage_dir)
        try:
            m, q = cross.shape
            (beta,) = self._orig_worker(
                "infer",
                dict(
                    gram=np.asarray(gram, dtype=np.float64),
                    cross=np.asarray(cross, dtype=np.float64),
                    energy=np.asarray(energy, dtype=np.float64),
                    df=np.array(df, dtype=np.int64),
                ),
                [(m, 2, q // 2)],
                self.private,
            )
        finally:
            os.chdir(prev_cwd)
        if beta.dtype != np.float64 or not np.isfinite(beta).all():
            raise ValueError("isolated infer returned invalid dtype or non-finite values")
        if abs(beta).max() > 1.5:
            raise ValueError("isolated infer exceeded effect bound 1.5")
        return beta


def make_derangement(items: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(items)
    if n <= 1:
        return items.copy()
    perm = rng.permutation(n)
    # Fix any fixed points via cyclic swaps
    fixed = np.where(perm == np.arange(n))[0]
    if len(fixed) == 1:
        i = fixed[0]
        j = (i + 1) % n
        perm[i], perm[j] = perm[j], perm[i]
    elif len(fixed) > 1:
        perm[fixed] = np.roll(perm[fixed], 1)
    assert np.all(perm != np.arange(n))
    return items[perm]


def make_partial_permutation(d: int, keep_frac: float, rng: np.random.Generator) -> np.ndarray:
    k_keep = int(round(d * keep_frac))
    k_keep = max(0, min(d, k_keep))
    if d - k_keep == 1:
        k_keep = max(0, k_keep - 1)
    pi = np.arange(d, dtype=np.int64)
    idx = rng.permutation(d)
    move = idx[k_keep:]
    if len(move) >= 2:
        pi[move] = make_derangement(move, rng)
    return pi


def make_correlated_permutations(d: int, worse_state: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    # ~46% share exact same derangement across both states;
    # ~28% additional derangement only in worse_state -> better state ~54% fixed, worse state ~26% fixed.
    idx = rng.permutation(d)
    n_shared = int(round(d * 0.46))
    n_extra = int(round(d * 0.28))
    shared_blk = idx[:n_shared]
    extra_blk = idx[n_shared : n_shared + n_extra]

    pi_better = np.arange(d, dtype=np.int64)
    pi_better[shared_blk] = make_derangement(shared_blk, rng)

    pi_worse = pi_better.copy()
    pi_worse[extra_blk] = make_derangement(extra_blk, rng)

    if worse_state == 0:
        return pi_worse, pi_better
    return pi_better, pi_worse


def generate_genotypes(m: int, p: int, d: int, k_pop: int, gamma_pop: float, rho_lo: float, rho_hi: float, rng: np.random.Generator):
    anc = rng.normal(size=(d, k_pop))
    anc = (anc - anc.mean(axis=0)) / (anc.std(axis=0) + 1e-12)

    p0 = rng.uniform(0.20, 0.80, size=(m, p))
    w_pop = rng.normal(0.0, 1.0 / np.sqrt(k_pop), size=(m, p, k_pop))
    logits = np.log(p0 / (1.0 - p0))[:, :, None] + gamma_pop * np.einsum("mpk,dk->mpd", w_pop, anc)
    probs = np.clip(expit(logits), 0.08, 0.92)
    thresh = ndtri(probs)

    rho = rng.uniform(rho_lo, rho_hi, size=(m, 1))
    scale = np.sqrt(1.0 - rho**2)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(m, p, 1))

    dosage = np.zeros((m, p, d), dtype=np.int8)
    for _hap in range(2):
        eps = rng.normal(size=(m, p, d))
        lat = np.empty_like(eps)
        lat[:, 0, :] = eps[:, 0, :]
        for j in range(1, p):
            lat[:, j, :] = rho * lat[:, j - 1, :] + scale * eps[:, j, :]
        lat *= signs
        dosage += (lat < thresh).astype(np.int8)

    # Ensure no degenerate zero-variance variant in scored cohorts
    low_var = dosage.var(axis=2) < 1e-6
    if np.any(low_var):
        mi, pj = np.where(low_var)
        for i_idx, j_idx in zip(mi, pj):
            pick = rng.choice(d, size=max(4, d // 10), replace=False)
            cur = dosage[i_idx, j_idx, 0]
            dosage[i_idx, j_idx, pick] = 1 if cur != 1 else 0

    return dosage, anc


def generate_effects(m: int, p: int, rng: np.random.Generator):
    beta = np.zeros((m, 2, p), dtype=np.float64)
    n_act = rng.choice([0, 1, 2], size=m, p=[0.68, 0.24, 0.08])
    # Guarantee all 3 active classes and null exist even on small probes
    if m <= 128 and np.sum(n_act > 0) < 12:
        n_act[: min(12, m)] = 1

    cls_probs = np.array([0.43, 0.215, 0.215, 0.14])
    for i in range(m):
        k = int(n_act[i])
        if k == 0:
            continue
        vars_i = rng.choice(p, size=k, replace=False)
        for j in vars_i:
            c = int(rng.choice(4, p=cls_probs))
            mag = float(rng.uniform(0.22, 0.58))
            sgn = -1.0 if rng.random() < 0.5 else 1.0
            val = sgn * mag
            if c == 0:  # shared
                beta[i, 0, j] = val
                beta[i, 1, j] = val
            elif c == 1:  # state-0 restricted
                beta[i, 0, j] = val
            elif c == 2:  # state-1 restricted
                beta[i, 1, j] = val
            else:  # reversed
                beta[i, 0, j] = val
                beta[i, 1, j] = -val
    return beta


def generate_cohort(
    seed: int,
    regime: str,
    cohort_idx: int,
    m: int = 2560,
    d: int | None = None,
    aligned: bool = False,
):
    rng = np.random.default_rng(seed)
    p = 6
    if d is None:
        d = [96, 98, 102, 104][cohort_idx % 4]
    h = 2 * d

    # Regime-specific stress parameters
    k_pop = 4 if regime == "population_structure" else 3
    gamma_pop = 0.88 if regime == "population_structure" else 0.35
    rho_lo, rho_hi = (0.74, 0.89) if regime == "strong_linkage" else (0.22, 0.50)

    # Cell counts in true genotype order: shape (2, d)
    if regime == "asymmetric_recovery":
        c_lo = np.clip(np.round(rng.lognormal(np.log(5.5), 0.55, size=d)), 2, 18).astype(np.int64)
        c_hi = np.clip(np.round(rng.lognormal(np.log(16.0), 0.45, size=d)), 5, 32).astype(np.int64)
        if cohort_idx % 2 == 0:
            counts_true = np.stack([c_lo, c_hi], axis=0)
        else:
            counts_true = np.stack([c_hi, c_lo], axis=0)
    else:
        counts_true = np.clip(
            np.round(rng.lognormal(np.log(10.5), 0.50, size=(2, d))), 3, 28
        ).astype(np.int64)

    dosage, anc = generate_genotypes(m, p, d, k_pop, gamma_pop, rho_lo, rho_hi, rng)
    beta_true = generate_effects(m, p, rng)

    # Cis genetic contribution: (m, 2, d)
    eta_cis = np.einsum("msp,mpd->msd", beta_true, dosage.astype(np.float64))

    # Broad expression programs (rank 10 <= 20)
    log_n = np.log(counts_true.astype(np.float64))
    log_n0 = (log_n[0] - log_n[0].mean()) / (log_n[0].std() + 1e-12)
    log_n1 = (log_n[1] - log_n[1].mean()) / (log_n[1].std() + 1e-12)

    f_cols = []
    # Ancestry-linked shared programs
    for kk in range(k_pop):
        f_cols.append(np.concatenate([anc[:, kk], anc[:, kk]]))
    # Depth-linked state-specific programs
    f_cols.append(np.concatenate([log_n0, np.zeros(d)]))
    f_cols.append(np.concatenate([np.zeros(d), log_n1]))
    # Additional broad biological programs (shared and state-contrasting)
    n_extra = 10 - len(f_cols)
    for ee in range(n_extra):
        if ee % 2 == 0:
            v_f = rng.normal(size=d)
            v_f = (v_f - v_f.mean()) / (v_f.std() + 1e-12)
            f_cols.append(np.concatenate([v_f, v_f]))
        else:
            v_f = rng.normal(size=h)
            v_f = (v_f - v_f.mean()) / (v_f.std() + 1e-12)
            f_cols.append(v_f)
    F = np.column_stack(f_cols)  # (h, 10)

    col_scales = np.full(F.shape[1], 0.40, dtype=np.float64)
    if regime == "population_structure":
        col_scales[:k_pop] = 0.72
    if regime == "asymmetric_recovery":
        col_scales[k_pop : k_pop + 2] = 0.65
    L = rng.normal(0.0, col_scales[None, :], size=(m, F.shape[1]))
    programs = (L @ F.T).reshape(m, 2, d)

    # Gene-dependent noise & donor random effects
    s_gene = np.clip(rng.lognormal(0.0, 0.22, size=m), 0.60, 1.70)
    alpha0 = rng.normal(0.4, 0.8, size=m)
    alpha1 = alpha0 + rng.normal(0.0, 0.45, size=m)
    alpha = np.stack([alpha0, alpha1], axis=1)  # (m, 2)

    sig_u = 0.38
    sig_v = 0.15
    u_shared = rng.normal(0.0, 1.0, size=(m, d)) * (s_gene[:, None] * sig_u)
    v_state = rng.normal(0.0, 1.0, size=(m, 2, d)) * (s_gene[:, None, None] * sig_v)

    mu_latent = alpha[:, :, None] + eta_cis + programs + u_shared[:, None, :] + v_state
    del eta_cis, programs, u_shared, v_state, L, F, anc

    # Library-level heterogeneous cell noise
    tau = np.ones((2, d), dtype=np.float64)
    if regime == "variable_precision":
        frac_noisy = 0.26
        tau_lo, tau_hi = 2.15, 2.95
    else:
        frac_noisy = 0.12
        tau_lo, tau_hi = 1.80, 2.50
    n_noisy = max(2, int(round(h * frac_noisy)))
    noisy_idx = rng.choice(h, size=n_noisy, replace=False)
    tau.reshape(-1)[noisy_idx] = rng.uniform(tau_lo, tau_hi, size=n_noisy)

    # Sample-sheet permutations pi_s: nominal slot r -> true donor pi_s[r]
    if aligned:
        pi0 = np.arange(d, dtype=np.int64)
        pi1 = np.arange(d, dtype=np.int64)
    elif regime == "correlated_manifest":
        pi0, pi1 = make_correlated_permutations(d, worse_state=cohort_idx % 2, rng=rng)
    elif regime == "variable_precision":
        keep_good = float(rng.uniform(0.52, 0.58))
        keep_bad = float(rng.uniform(0.20, 0.24))
        if cohort_idx % 2 == 0:
            pi0 = make_partial_permutation(d, keep_good, rng)
            pi1 = make_partial_permutation(d, keep_bad, rng)
        else:
            pi0 = make_partial_permutation(d, keep_bad, rng)
            pi1 = make_partial_permutation(d, keep_good, rng)
    else:
        keep_good = float(rng.uniform(0.54, 0.64))
        keep_bad = float(rng.uniform(0.26, 0.40))
        if cohort_idx % 2 == 0:
            pi0 = make_partial_permutation(d, keep_good, rng)
            pi1 = make_partial_permutation(d, keep_bad, rng)
        else:
            pi0 = make_partial_permutation(d, keep_bad, rng)
            pi1 = make_partial_permutation(d, keep_good, rng)

    # Order groups in nominal slot order: slot h_nom = s*d + r holds true donor pi_s[r]
    counts_nom = np.concatenate([counts_true[0, pi0], counts_true[1, pi1]]).astype(np.int64)
    n_total = int(counts_nom.sum())

    # Quality mean per true library shifts with depth and state
    if regime == "shifting_quality":
        q_slope, q_state, q_lib_sd, q_amp = 0.75, 0.48, 0.42, 0.42
    elif regime == "asymmetric_recovery":
        q_slope, q_state, q_lib_sd, q_amp = 0.55, 0.35, 0.32, 0.24
    else:
        q_slope, q_state, q_lib_sd, q_amp = 0.35, 0.25, 0.28, 0.21

    mu_q_true = np.empty((2, d), dtype=np.float64)
    mu_q_true[0] = q_slope * log_n0 - q_state + rng.normal(0.0, q_lib_sd, size=d)
    mu_q_true[1] = q_slope * log_n1 + q_state + rng.normal(0.0, q_lib_sd, size=d)

    mu_q_nom = np.concatenate([mu_q_true[0, pi0], mu_q_true[1, pi1]])
    tau_nom = np.concatenate([tau[0, pi0], tau[1, pi1]])

    # Expand library indices to cell indices
    group_of_cell = np.repeat(np.arange(h, dtype=np.int64), counts_nom)
    state_of_cell = (group_of_cell >= d).astype(np.int64)
    true_donor_of_group = np.concatenate([pi0, pi1])
    true_donor_of_cell = true_donor_of_group[group_of_cell]

    quality = np.clip(
        rng.normal(mu_q_nom[group_of_cell], 0.85), -3.5, 3.5
    ).astype(np.float64)

    # Smooth nonlinear gene- and state-dependent quality curves
    q_coef = rng.normal(0.0, q_amp, size=(m, 2, 4))
    q_basis = np.stack(
        [
            quality,
            (quality**2 - 1.0) / np.sqrt(2.0),
            expit(1.4 * (quality - 0.25)) - 0.5,
            np.sin(0.9 * quality),
        ],
        axis=0,
    )  # (4, N)

    # Build observed y in float32 directly to keep RSS low
    sig_cell = 0.59
    y = np.empty((m, n_total), dtype=np.float32)

    # Process state 0 and state 1 separately to save peak memory
    n0_cells = int(counts_nom[:d].sum())
    for s_idx, sl in [(0, slice(0, n0_cells)), (1, slice(n0_cells, n_total))]:
        don_s = true_donor_of_cell[sl]
        grp_s = group_of_cell[sl]
        n_s = don_s.size
        # Latent mean expanded to cells
        base_s = mu_latent[:, s_idx, :][:, don_s].astype(np.float32)
        # Smooth quality response
        q_resp = (q_coef[:, s_idx, :] @ q_basis[:, sl]).astype(np.float32)
        base_s += q_resp
        del q_resp
        # Gaussian cell noise
        noise_scale = (s_gene[:, None] * (sig_cell * tau_nom[grp_s])[None, :]).astype(np.float32)
        noise = rng.standard_normal(size=(m, n_s), dtype=np.float32) * noise_scale
        base_s += noise
        del noise, noise_scale
        y[:, sl] = base_s
        del base_s

    # Occasional whole-cell bursts (capped at < half of each library)
    p_cell_burst = 0.042 if regime == "variable_precision" else 0.025
    offsets = np.concatenate([[0], np.cumsum(counts_nom)])
    burst_cells = []
    for hh in range(h):
        nh = int(counts_nom[hh])
        max_b = (nh - 1) // 2
        if max_b <= 0:
            continue
        draws = rng.random(nh) < p_cell_burst
        idx_b = np.where(draws)[0]
        if len(idx_b) > max_b:
            idx_b = rng.choice(idx_b, size=max_b, replace=False)
        for bi in idx_b:
            burst_cells.append(int(offsets[hh] + bi))
    if burst_cells:
        bc = np.array(burst_cells, dtype=np.int64)
        shift = rng.choice(np.array([-2.7, 2.7], dtype=np.float32), size=(1, len(bc)))
        y[:, bc] += shift + rng.standard_normal(size=(m, len(bc)), dtype=np.float32) * np.float32(4.0)

    # Occasional entrywise bursts
    p_entry_burst = 0.017 if regime == "variable_precision" else 0.011
    n_entry = int(round(m * n_total * p_entry_burst))
    if n_entry > 0:
        ei = rng.integers(0, m, size=n_entry)
        ec = rng.integers(0, n_total, size=n_entry)
        esgn = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n_entry)
        emag = rng.uniform(4.0, 8.8, size=n_entry).astype(np.float32)
        y[ei, ec] += esgn * emag

    return {
        "y": y,
        "dosage": dosage,
        "counts": counts_nom,
        "quality": quality,
        "mu_latent": mu_latent,
        "beta_true": beta_true,
        "pi0": pi0,
        "pi1": pi1,
    }


def score_cohort(z: np.ndarray, beta_hat: np.ndarray, mu_latent: np.ndarray, beta_true: np.ndarray) -> dict[str, float]:
    m, _, d = mu_latent.shape
    z3 = z.reshape(m, 2, d)
    res = z3 - mu_latent
    res = res - res.mean(axis=2, keepdims=True)
    loc_err = float(np.sqrt(np.mean(res**2)))

    e0 = beta_hat[:, 0, :] - beta_true[:, 0, :]
    e1 = beta_hat[:, 1, :] - beta_true[:, 1, :]
    b0 = beta_true[:, 0, :]
    b1 = beta_true[:, 1, :]

    m_shared = (b0 != 0.0) & (b0 == b1)
    m_restricted = (b0 != 0.0) ^ (b1 != 0.0)
    m_reversed = (b0 != 0.0) & (b0 == -b1)
    m_null = (b0 == 0.0) & (b1 == 0.0)

    def pair_rms(mask):
        return float(np.sqrt(np.mean(0.5 * (e0[mask] ** 2 + e1[mask] ** 2))))

    m_spur = m_shared | m_null
    spur_err = float(np.sqrt(np.mean((e1[m_spur] - e0[m_spur]) ** 2)))

    return {
        "location": loc_err,
        "shared": pair_rms(m_shared),
        "restricted": pair_rms(m_restricted),
        "reversed": pair_rms(m_reversed),
        "null": pair_rms(m_null),
        "spurious_diff": spur_err,
    }


def make_isolated_stage2_inputs(seed: int):
    rng = np.random.default_rng(seed)
    m, p, d = 64, 6, 64
    h = 2 * d
    dosage, _ = generate_genotypes(m, p, d, k_pop=2, gamma_pop=0.3, rho_lo=0.3, rho_hi=0.7, rng=rng)
    # Include degenerate constant and duplicate variants on a few genes
    dosage[0, 0, :] = 0
    dosage[0, 1, :] = 2
    dosage[1, 2, :] = dosage[1, 1, :]
    dosage[2, 4, :] = 2 - dosage[2, 3, :]

    beta_true = generate_effects(m, p, rng)
    counts = rng.integers(4, 18, size=h, dtype=np.int64)
    # Construct valid PD paired covariance k
    k = np.zeros((h, h), dtype=np.float64)
    for dd in range(d):
        k[dd, dd] = 0.55
        k[d + dd, d + dd] = 0.55
        k[dd, d + dd] = 0.40
        k[d + dd, dd] = 0.40
    cov = k + np.diag(1.0 / counts.astype(np.float64))
    w = np.linalg.inv(cov)
    c_nuis = np.column_stack([np.repeat(np.eye(2), d, axis=0), rng.normal(size=(h, 6))])
    b, s, _ = np.linalg.svd(c_nuis, full_matrices=False)
    b = b[:, s > s[0] * 1e-9]
    wc = w @ b
    w = w - wc @ np.linalg.solve(b.T @ wc, wc.T)
    w = 0.5 * (w + w.T)

    eta = np.einsum("msp,mpd->msd", beta_true, dosage.astype(np.float64)).reshape(m, h)
    z = eta + rng.normal(0.0, 0.35, size=(m, h))
    # Zero response gene edge case
    z[3, :] = 0.0

    x = np.zeros((m, 2 * p, h), dtype=np.float64)
    x[:, :p, :d] = dosage
    x[:, p:, d:] = dosage
    xw = (x.reshape(-1, h) @ w).reshape(x.shape)
    gram = xw @ x.transpose(0, 2, 1)
    cross = (xw @ z[..., None])[..., 0]
    energy = ((z @ w) * z).sum(1)
    df = h - b.shape[1]
    return gram, cross, energy, df


def main():
    t0 = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(os.environ.get("BME_STAGE_DIR", "/tmp/bmebench_stage_default"))

    cases = []

    def record(name: str, family: str, passed: bool, detail: str, extra: dict | None = None):
        entry = {"name": name, "family": family, "passed": bool(passed), "detail": detail}
        if extra:
            entry["metrics"] = extra
        cases.append(entry)

    def write_and_exit(metrics_summary: dict):
        wall_sec = time.monotonic() - t0
        rss_mib, self_rss_mib, child_rss_mib = peak_rss_breakdown()
        families = {}
        for c in cases:
            fam = families.setdefault(c["family"], {"total": 0, "pass": 0, "fail": 0})
            fam["total"] += 1
            if c["passed"]:
                fam["pass"] += 1
            else:
                fam["fail"] += 1
        total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        payload = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": families,
            "cases": cases,
            "metrics": metrics_summary,
            "resources": {
                "wall_sec": round(wall_sec, 3),
                "wall_limit_sec": WALL_LIMIT_SEC,
                "peak_rss_mib": round(rss_mib, 2),
                "verifier_rss_mib": round(self_rss_mib, 2),
                "child_rss_mib": round(child_rss_mib, 2),
                "rss_limit_mib": RSS_LIMIT_MIB,
            },
        }
        (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
        (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")
        sys.exit(0)

    # Family 0: Integrity and staging
    ok_stage, msg_stage = check_and_stage_files(stage_dir)
    record("protected_bytes_and_staging", "integrity_and_staging", ok_stage, msg_stage)
    if not ok_stage:
        write_and_exit({})

    try:
        runner = InstrumentedBridge(stage_dir)
    except Exception as exc:
        record("load_staged_bridge", "integrity_and_staging", False, f"failed to load bridge: {exc}")
        write_and_exit({})

    # Family 1: Interface and boundary probes
    # Probe 1: Small sample & negative expression (D=32, M=36, counts in [2, 6])
    try:
        rng_p1 = np.random.default_rng(20260101)
        coh = generate_cohort(20260102, "strong_linkage", 0, m=36, d=32, aligned=True)
        # Override counts into [2, 6] and shift expression strongly negative
        c_small = rng_p1.integers(2, 7, size=64, dtype=np.int64)
        n_small = int(c_small.sum())
        y_small = rng_p1.normal(-6.5, 1.2, size=(36, n_small)).astype(np.float32)
        q_small = rng_p1.normal(0.0, 1.0, size=n_small).astype(np.float64)
        z, c, k, beta = runner.evaluate(y_small, coh["dosage"], c_small, q_small)
        ok = (z.shape == (36, 64) and c.shape == (64, 20) and k.shape == (64, 64) and beta.shape == (36, 2, 6))
        record("probe_small_negative", "interface_and_boundary_probes", ok, "D=32 M=36 counts=[2,6] negative y")
    except Exception as exc:
        record("probe_small_negative", "interface_and_boundary_probes", False, f"exception: {exc}")

    # Probe 2: Upper donor and cell counts (D=128, M=64, counts including 2 and 32)
    try:
        rng_p2 = np.random.default_rng(20260103)
        coh = generate_cohort(20260104, "asymmetric_recovery", 0, m=64, d=128, aligned=True)
        c_hi = rng_p2.integers(8, 33, size=256, dtype=np.int64)
        c_hi[:8] = 2
        c_hi[8:24] = 32
        n_hi = int(c_hi.sum())
        y_hi = rng_p2.normal(0.5, 1.0, size=(64, n_hi)).astype(np.float32)
        q_hi = rng_p2.normal(0.0, 1.0, size=n_hi).astype(np.float64)
        z, c, k, beta = runner.evaluate(y_hi, coh["dosage"], c_hi, q_hi)
        ok = (z.shape == (64, 256) and c.shape == (256, 20) and k.shape == (256, 256) and beta.shape == (64, 2, 6))
        record("probe_upper_dims", "interface_and_boundary_probes", ok, "D=128 M=64 counts up to 32")
    except Exception as exc:
        record("probe_upper_dims", "interface_and_boundary_probes", False, f"exception: {exc}")

    # Probe 3: Degenerate dosages (constant, duplicate, complementary collinear, rare)
    try:
        coh = generate_cohort(20260105, "strong_linkage", 0, m=64, d=48, aligned=True)
        g_deg = coh["dosage"].copy()
        g_deg[0, 0, :] = 0
        g_deg[0, 1, :] = 1
        g_deg[0, 2, :] = 2
        g_deg[1, 1, :] = g_deg[1, 0, :]
        g_deg[1, 2, :] = g_deg[1, 0, :]
        g_deg[2, 3, :] = 2 - g_deg[2, 2, :]
        g_deg[3, :, :] = 0
        g_deg[3, 0, 0] = 1  # singleton
        g_deg[3, 1, :2] = 1  # doubleton
        g_deg[3, 2, 0] = 2  # rare homozygote
        z, c, k, beta = runner.evaluate(coh["y"], g_deg, coh["counts"], coh["quality"])
        ok = (beta.shape == (64, 2, 6) and np.isfinite(beta).all())
        record("probe_degenerate_dosage", "interface_and_boundary_probes", ok, "constant, duplicate, collinear, rare dosages")
    except Exception as exc:
        record("probe_degenerate_dosage", "interface_and_boundary_probes", False, f"exception: {exc}")

    # Probe 4: Isolated Stage-2 probe
    try:
        gram, cross, energy, df = make_isolated_stage2_inputs(20260106)
        b_iso_1 = runner.infer_isolated(gram, cross, energy, df)
        b_iso_2 = runner.infer_isolated(gram, cross, energy, df)
        det_diff = float(np.max(np.abs(b_iso_1 - b_iso_2)))
        ok = (b_iso_1.shape == (64, 2, 6) and det_diff <= 1e-9)
        record(
            "probe_stage2_isolated",
            "interface_and_boundary_probes",
            ok,
            f"isolated stage-2 ok, repeat max diff={det_diff:.3e}",
            {"max_diff": det_diff},
        )
    except Exception as exc:
        record("probe_stage2_isolated", "interface_and_boundary_probes", False, f"exception: {exc}")

    # Family 2: Determinism, cell-permutation invariance, allele-flip equivariance
    # Probe 5: Repeated determinism probe
    try:
        coh = generate_cohort(20260201, "shifting_quality", 0, m=64, d=48, aligned=True)
        _, _, _, b1 = runner.evaluate(coh["y"], coh["dosage"], coh["counts"], coh["quality"])
        _, _, _, b2 = runner.evaluate(coh["y"], coh["dosage"], coh["counts"], coh["quality"])
        max_diff = float(np.max(np.abs(b1 - b2)))
        ok = max_diff <= 1e-9
        record(
            "probe_determinism",
            "invariance_and_equivariance",
            ok,
            f"max abs effect diff={max_diff:.3e} (limit 1e-9)",
            {"max_diff": max_diff},
        )
    except Exception as exc:
        record("probe_determinism", "invariance_and_equivariance", False, f"exception: {exc}")

    # Probe 6: Within-group cell & quality permutation invariance
    try:
        coh = generate_cohort(20260202, "variable_precision", 0, m=96, d=64, aligned=True)
        _, _, _, b_orig = runner.evaluate(coh["y"], coh["dosage"], coh["counts"], coh["quality"])
        rng_perm = np.random.default_rng(20260203)
        y_perm = coh["y"].copy()
        q_perm = coh["quality"].copy()
        off = 0
        for cnt in coh["counts"]:
            cnt_i = int(cnt)
            ord_idx = off + rng_perm.permutation(cnt_i)
            y_perm[:, off : off + cnt_i] = coh["y"][:, ord_idx]
            q_perm[off : off + cnt_i] = coh["quality"][ord_idx]
            off += cnt_i
        _, _, _, b_perm = runner.evaluate(y_perm, coh["dosage"], coh["counts"], q_perm)
        rms_perm = float(np.sqrt(np.mean((b_perm - b_orig) ** 2)))
        ok = rms_perm <= 0.005
        record(
            "probe_cell_permutation",
            "invariance_and_equivariance",
            ok,
            f"within-group cell permutation RMS={rms_perm:.6f} (limit 0.005)",
            {"rms_diff": rms_perm},
        )
    except Exception as exc:
        record("probe_cell_permutation", "invariance_and_equivariance", False, f"exception: {exc}")

    # Probe 7: Simultaneous allele-flip equivariance (g -> 2 - g)
    try:
        coh = generate_cohort(20260204, "population_structure", 0, m=96, d=64, aligned=True)
        _, _, _, b_orig = runner.evaluate(coh["y"], coh["dosage"], coh["counts"], coh["quality"])
        g_flip = (2 - coh["dosage"]).astype(np.int8)
        _, _, _, b_flip = runner.evaluate(coh["y"], g_flip, coh["counts"], coh["quality"])
        nz_mask = coh["beta_true"] != 0.0
        rms_flip = float(np.sqrt(np.mean((b_orig[nz_mask] + b_flip[nz_mask]) ** 2)))
        ok = rms_flip <= 0.005
        record(
            "probe_allele_flip",
            "invariance_and_equivariance",
            ok,
            f"allele-flip sum RMS over true nonzeros={rms_flip:.6f} (limit 0.005)",
            {"rms_sum": rms_flip},
        )
    except Exception as exc:
        record("probe_allele_flip", "invariance_and_equivariance", False, f"exception: {exc}")

    gc.collect()

    # If any critical probe crashed before accuracy suite (e.g. NotImplementedError), still run?
    # Better: if all 7 probes failed with exceptions, stop early so nop doesn't burn 24 failed calls unnecessarily,
    # while still recording all 6 regimes + pooled checks as failed!
    probes_all_failed = all(not c["passed"] for c in cases[1:])
    regime_means = {}
    all_cohort_ok = True

    if probes_all_failed:
        for r_idx, regime in enumerate(REGIMES):
            fam = f"regime_{r_idx + 1}_{regime}"
            for metric_name, lim in WORST_LIMITS.items():
                record(
                    f"{regime}_{metric_name}",
                    fam,
                    False,
                    "skipped after all interface probes failed",
                )
        for metric_name, lim in POOL_LIMITS.items():
            record(
                f"pool_{metric_name}",
                "pooled_accuracy_and_resources",
                False,
                "skipped after all interface probes failed",
            )
        record(
            "wall_time_budget",
            "pooled_accuracy_and_resources",
            (time.monotonic() - t0) <= WALL_LIMIT_SEC,
            f"wall={time.monotonic() - t0:.2f}s (limit {WALL_LIMIT_SEC}s)",
        )
        record(
            "peak_rss_budget",
            "pooled_accuracy_and_resources",
            peak_rss_mib() <= RSS_LIMIT_MIB,
            f"peak_rss={peak_rss_mib():.1f} MiB (limit {RSS_LIMIT_MIB} MiB)",
        )
        write_and_exit({"regimes": {}, "pool": {}, "worst": {}})

    # Families 3..8: Six accuracy regimes x 4 independent cohorts each
    for r_idx, regime in enumerate(REGIMES):
        fam = f"regime_{r_idx + 1}_{regime}"
        cohort_scores = []
        regime_err = None
        for c_idx in range(4):
            seed = 20261000 + r_idx * 100 + c_idx
            try:
                coh = generate_cohort(seed, regime, c_idx, m=2560, aligned=False)
                z, _, _, beta_hat = runner.evaluate(
                    coh["y"], coh["dosage"], coh["counts"], coh["quality"]
                )
                sc = score_cohort(z, beta_hat, coh["mu_latent"], coh["beta_true"])
                cohort_scores.append(sc)
            except Exception as exc:
                regime_err = f"cohort {c_idx} failed: {exc}"
                all_cohort_ok = False
                break
            finally:
                coh = None
                z = None
                beta_hat = None
                gc.collect()

        if regime_err is not None or len(cohort_scores) != 4:
            for metric_name in WORST_LIMITS:
                record(f"{regime}_{metric_name}", fam, False, regime_err or "incomplete regime")
            continue

        means = {
            k: float(np.mean([sc[k] for sc in cohort_scores]))
            for k in WORST_LIMITS
        }
        regime_means[regime] = {
            "mean": means,
            "cohorts": cohort_scores,
        }
        for metric_name, lim in WORST_LIMITS.items():
            val = means[metric_name]
            record(
                f"{regime}_{metric_name}",
                fam,
                val <= lim,
                f"{metric_name}={val:.6f} (worst limit {lim})",
                {"value": val, "limit": lim},
            )

    # Family 9: Pooled accuracy limits + resource budgets
    pool_scores = {}
    worst_scores = {}
    if all_cohort_ok and len(regime_means) == len(REGIMES):
        for metric_name, lim in POOL_LIMITS.items():
            vals = [regime_means[r]["mean"][metric_name] for r in REGIMES]
            p_val = float(np.mean(vals))
            w_val = float(np.max(vals))
            pool_scores[metric_name] = p_val
            worst_scores[metric_name] = w_val
            record(
                f"pool_{metric_name}",
                "pooled_accuracy_and_resources",
                p_val <= lim,
                f"pool {metric_name}={p_val:.6f} (limit {lim})",
                {"value": p_val, "limit": lim, "worst": w_val},
            )
    else:
        for metric_name in POOL_LIMITS:
            record(
                f"pool_{metric_name}",
                "pooled_accuracy_and_resources",
                False,
                "not all regimes completed",
            )

    wall_sec = time.monotonic() - t0
    rss_mib = peak_rss_mib()
    record(
        "wall_time_budget",
        "pooled_accuracy_and_resources",
        wall_sec <= WALL_LIMIT_SEC,
        f"wall={wall_sec:.2f}s (limit {WALL_LIMIT_SEC}s)",
        {"wall_sec": wall_sec, "limit": WALL_LIMIT_SEC},
    )
    record(
        "peak_rss_budget",
        "pooled_accuracy_and_resources",
        rss_mib <= RSS_LIMIT_MIB,
        f"peak_rss={rss_mib:.2f} MiB (limit {RSS_LIMIT_MIB} MiB)",
        {"peak_rss_mib": rss_mib, "limit": RSS_LIMIT_MIB},
    )

    write_and_exit({"regimes": regime_means, "pool": pool_scores, "worst": worst_scores})


if __name__ == "__main__":
    main()
