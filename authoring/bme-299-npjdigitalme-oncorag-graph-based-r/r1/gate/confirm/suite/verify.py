#!/usr/bin/env python3
"""Hidden verifier for specimen-linked molecular evidence retrieval.

Strictly enforces CONTRACT.md:
- Prefix immutability of /workspace/reranker.py against /opt/clinical/reranker.py
- Authentic graph building & affinity scoring via /opt/clinical/graph.py and /opt/clinical/reranker.py
- Fresh default GraphReranker() instance per chart
- Determinism, statelessness (order independence), and adversarial edge-case hard invariants
- Peak memory budget (<= 3 GiB)
- 12 hidden clinical regimes x 512 independent charts (6,144 charts total, B=8, K=5, L=14)
- Exact unrounded pooled and worst-regime checks across all 5 clinical/calibration losses
"""
from __future__ import annotations

import concurrent.futures
import copy
import importlib.util
import json
import multiprocessing
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ORIG_CLINICAL_DIR = Path("/opt/clinical")
WORKSPACE_DIR = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

GENES = [
    "EGFR", "KRAS", "TP53", "PIK3CA", "BRAF", "ERBB2", "ALK", "MET",
    "BRCA1", "BRCA2", "PALB2", "ATM", "PTEN", "APC", "STK11", "CDKN2A",
]

# Scoring thresholds strictly from CONTRACT.md
POOLED_GATES = {
    "link_brier": 0.0475,
    "finding_miss": 0.1310,
    "negative_miss": 0.1700,
    "false_attribution": 0.01676,
    "insufficient_release": 0.1060,
}

WORST_GATES = {
    "link_brier": 0.0618,
    "finding_miss": 0.2030,
    "negative_miss": 0.2510,
    "false_attribution": 0.0229,
    "insufficient_release": 0.1280,
}

CHARTS_PER_REGIME = 512
BASE_SEED = 372977647

# 12 hidden clinical oncology regimes.
# Biologically authentic low-depth somatic sequencing, FFPE substitution error rates
# (~0.9-1.5% baseline, ~5-7.5% batch-correlated FFPE artifacts), longitudinal multi-block
# biopsy collection dates with administrative batch offsets, and graph-diffused accession aliases.
REGIME_SPECS: List[Dict[str, Any]] = [
    dict(
        name="baseline_mixed", lab=(0.72, 0.33, 0.9, 0.23),
        mean_depth=5.08, reg_depth=4.85, p_drop=0.16, reg_p_drop=0.16,
        purity_lo=0.28, purity_hi=0.66, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.010, p_batch_art=0.10, art_eps=0.055, overdisp=0.02,
        p_truncal=0.25, p_absent=0.07, ccf_lo=0.70, ccf_hi=1.0, min_diff_loci=2,
        day_gap_lo=10, day_gap_hi=42, p_date_nan=0.24, date_std=14.0,
        p_date_offset=0.45, offset_max=35, p_date_outlier=0.06, p_equal_reg_day=0.25,
        p_tag_keep=0.19, p_tag_confuse=0.12,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
    dict(
        name="batch_date_offsets", lab=(1.35, 0.32, 1, 0.34),
        mean_depth=5.18, reg_depth=4.85, p_drop=0.15, reg_p_drop=0.16,
        purity_lo=0.29, purity_hi=0.67, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.010, p_batch_art=0.09, art_eps=0.050, overdisp=0.02,
        p_truncal=0.25, p_absent=0.07, ccf_lo=0.70, ccf_hi=1.0, min_diff_loci=2,
        day_gap_lo=12, day_gap_hi=48, p_date_nan=0.14, date_std=10.0,
        p_date_offset=0.92, offset_max=70, p_date_outlier=0.05, p_equal_reg_day=0.20,
        p_tag_keep=0.18, p_tag_confuse=0.12,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.40,
    ),
    dict(
        name="missing_and_noisy_dates", lab=(0.85, 0.33, 0.8, 0.2),
        mean_depth=5.48, reg_depth=5.15, p_drop=0.15, reg_p_drop=0.15,
        purity_lo=0.30, purity_hi=0.68, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.010, p_batch_art=0.09, art_eps=0.050, overdisp=0.02,
        p_truncal=0.24, p_absent=0.06, ccf_lo=0.72, ccf_hi=1.0, min_diff_loci=2,
        day_gap_lo=8, day_gap_hi=36, p_date_nan=0.55, date_std=22.0,
        p_date_offset=0.45, offset_max=40, p_date_outlier=0.16, p_equal_reg_day=0.45,
        p_tag_keep=0.21, p_tag_confuse=0.11,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.40,
    ),
    dict(
        name="accession_confusion_swaps", lab=(0.74, 0.3, 1, 0.26),
        mean_depth=5.38, reg_depth=5.05, p_drop=0.15, reg_p_drop=0.15,
        purity_lo=0.30, purity_hi=0.68, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.010, p_batch_art=0.09, art_eps=0.050, overdisp=0.02,
        p_truncal=0.24, p_absent=0.06, ccf_lo=0.72, ccf_hi=1.0, min_diff_loci=2,
        day_gap_lo=10, day_gap_hi=42, p_date_nan=0.22, date_std=14.0,
        p_date_offset=0.45, offset_max=35, p_date_outlier=0.05, p_equal_reg_day=0.23,
        p_tag_keep=0.18, p_tag_confuse=0.24,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
    dict(
        name="accession_sparse_indirect", lab=(0.82, 0.29, 0.92, 0.27),
        mean_depth=5.65, reg_depth=5.30, p_drop=0.145, reg_p_drop=0.15,
        purity_lo=0.30, purity_hi=0.68, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.010, p_batch_art=0.09, art_eps=0.050, overdisp=0.02,
        p_truncal=0.24, p_absent=0.06, ccf_lo=0.72, ccf_hi=1.0, min_diff_loci=2,
        day_gap_lo=10, day_gap_hi=42, p_date_nan=0.22, date_std=14.0,
        p_date_offset=0.45, offset_max=35, p_date_outlier=0.05, p_equal_reg_day=0.23,
        p_tag_keep=0.10, p_tag_confuse=0.06,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
    dict(
        name="correlated_batch_artifacts", lab=(0.88, 0.34, 1.1, 0.3),
        mean_depth=5.58, reg_depth=5.25, p_drop=0.14, reg_p_drop=0.15,
        purity_lo=0.30, purity_hi=0.68, sigma_aliquot=0.09, sigma_purity_est=0.09,
        eps_base=0.013, p_batch_art=0.24, art_eps=0.075, overdisp=0.03,
        p_truncal=0.24, p_absent=0.06, ccf_lo=0.71, ccf_hi=1.0, min_diff_loci=2,
        day_gap_lo=10, day_gap_hi=42, p_date_nan=0.23, date_std=14.0,
        p_date_offset=0.45, offset_max=35, p_date_outlier=0.05, p_equal_reg_day=0.23,
        p_tag_keep=0.20, p_tag_confuse=0.11,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
    dict(
        name="noisy_register_low_depth", lab=(0.9, 0.35, 1, 0.22),
        mean_depth=5.28, reg_depth=2.25, p_drop=0.15, reg_p_drop=0.44,
        purity_lo=0.29, purity_hi=0.67, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.010, p_batch_art=0.10, art_eps=0.055, overdisp=0.02,
        p_truncal=0.24, p_absent=0.065, ccf_lo=0.72, ccf_hi=1.0, min_diff_loci=2,
        day_gap_lo=10, day_gap_hi=42, p_date_nan=0.23, date_std=14.0,
        p_date_offset=0.45, offset_max=35, p_date_outlier=0.055, p_equal_reg_day=0.23,
        p_tag_keep=0.20, p_tag_confuse=0.12,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
    dict(
        name="high_na_and_distractors", lab=(1, 0.34, 0.9, 0.45),
        mean_depth=5.08, reg_depth=4.85, p_drop=0.16, reg_p_drop=0.16,
        purity_lo=0.28, purity_hi=0.66, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.010, p_batch_art=0.10, art_eps=0.055, overdisp=0.02,
        p_truncal=0.25, p_absent=0.07, ccf_lo=0.70, ccf_hi=1.0, min_diff_loci=2,
        day_gap_lo=10, day_gap_hi=42, p_date_nan=0.24, date_std=14.0,
        p_date_offset=0.45, offset_max=35, p_date_outlier=0.06, p_equal_reg_day=0.25,
        p_tag_keep=0.19, p_tag_confuse=0.12,
        call_probs=(0.15, 0.09, 0.34, 0.42), p_distract=0.85,
    ),
    dict(
        name="subclonal_high_finding", lab=(0.88, 0.32, 1, 0.25),
        mean_depth=5.58, reg_depth=5.25, p_drop=0.15, reg_p_drop=0.15,
        purity_lo=0.29, purity_hi=0.65, sigma_aliquot=0.085, sigma_purity_est=0.08,
        eps_base=0.010, p_batch_art=0.10, art_eps=0.055, overdisp=0.025,
        p_truncal=0.24, p_absent=0.06, ccf_lo=0.52, ccf_hi=0.95, min_diff_loci=2,
        day_gap_lo=10, day_gap_hi=42, p_date_nan=0.23, date_std=14.0,
        p_date_offset=0.50, offset_max=40, p_date_outlier=0.055, p_equal_reg_day=0.23,
        p_tag_keep=0.19, p_tag_confuse=0.11,
        call_probs=(0.30, 0.16, 0.36, 0.18), p_distract=0.50,
    ),
    dict(
        name="low_tumor_fraction", lab=(0.85, 0.29, 0.85, 0.22),
        mean_depth=6.00, reg_depth=5.65, p_drop=0.14, reg_p_drop=0.15,
        purity_lo=0.20, purity_hi=0.43, sigma_aliquot=0.05, sigma_purity_est=0.055,
        eps_base=0.009, p_batch_art=0.085, art_eps=0.050, overdisp=0.02,
        p_truncal=0.24, p_absent=0.06, ccf_lo=0.72, ccf_hi=1.0, min_diff_loci=2,
        day_gap_lo=10, day_gap_hi=42, p_date_nan=0.22, date_std=14.0,
        p_date_offset=0.45, offset_max=35, p_date_outlier=0.05, p_equal_reg_day=0.23,
        p_tag_keep=0.20, p_tag_confuse=0.11,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
    dict(
        name="damaged_archival_dna", lab=(1.15, 0.29, 1.35, 0.32),
        mean_depth=4.75, reg_depth=4.40, p_drop=0.20, reg_p_drop=0.23,
        purity_lo=0.28, purity_hi=0.64, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.015, p_batch_art=0.18, art_eps=0.075, overdisp=0.025,
        p_truncal=0.24, p_absent=0.06, ccf_lo=0.72, ccf_hi=1.0, min_diff_loci=2,
        day_gap_lo=10, day_gap_hi=42, p_date_nan=0.22, date_std=14.0,
        p_date_offset=0.45, offset_max=35, p_date_outlier=0.05, p_equal_reg_day=0.23,
        p_tag_keep=0.20, p_tag_confuse=0.11,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
    dict(
        name="limited_clonal_diversity", lab=(0.75, 0.29, 1, 0.25),
        mean_depth=5.30, reg_depth=4.95, p_drop=0.15, reg_p_drop=0.16,
        purity_lo=0.28, purity_hi=0.66, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.010, p_batch_art=0.095, art_eps=0.055, overdisp=0.02,
        p_truncal=0.46, p_absent=0.08, ccf_lo=0.70, ccf_hi=1.0, min_diff_loci=1,
        day_gap_lo=10, day_gap_hi=42, p_date_nan=0.22, date_std=14.0,
        p_date_offset=0.45, offset_max=35, p_date_outlier=0.05, p_equal_reg_day=0.23,
        p_tag_keep=0.19, p_tag_confuse=0.11,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_orig_and_submitted():
    orig_graph = _load_module("_orig_clinical_graph", ORIG_CLINICAL_DIR / "graph.py")
    orig_reranker = _load_module("_orig_clinical_reranker", ORIG_CLINICAL_DIR / "reranker.py")
    sub_reranker = _load_module("_submitted_workspace_reranker", WORKSPACE_DIR / "reranker.py")
    return orig_graph, orig_reranker, sub_reranker


def _sample_clonal_ccf(rng: np.random.Generator, K: int, L: int, spec: Dict[str, Any]) -> np.ndarray:
    min_diff = int(spec.get("min_diff_loci", 2))
    ccf = np.zeros((K, L), dtype=float)
    for _ in range(32):
        perm = rng.permutation(K)
        clades = [
            [perm[0], perm[1]],
            [perm[2], perm[3], perm[4]],
            [perm[0], perm[1], perm[2]],
            [perm[3], perm[4]],
            [perm[2], perm[3]],
        ]
        ccf = np.zeros((K, L), dtype=float)
        for l in range(L):
            u = rng.random()
            if u < spec["p_absent"]:
                continue
            elif u < spec["p_absent"] + spec["p_truncal"]:
                ccf[:, l] = rng.uniform(0.85, 1.0)
            elif u < spec["p_absent"] + spec["p_truncal"] + 0.58 * (1.0 - spec["p_absent"] - spec["p_truncal"]):
                clade = clades[int(rng.integers(len(clades)))]
                for s in clade:
                    ccf[s, l] = rng.uniform(spec["ccf_lo"], spec["ccf_hi"])
            else:
                s = int(rng.integers(K))
                ccf[s, l] = rng.uniform(spec["ccf_lo"], spec["ccf_hi"])
        pres = (ccf > 0.0).astype(int)
        ok = True
        for s1 in range(K):
            for s2 in range(s1 + 1, K):
                if int(np.sum(pres[s1] != pres[s2])) < min_diff:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return ccf
    return ccf


def _amplification(rng, spec, owner, cellularity):
    """Synthetic fragment integrity panel and orthogonal target recovery controls.

    owner is slice x report, including the register. Only observations leave here.
    The hidden amount is in log2 expected amplifiable tumor genome equivalents.
    """
    T, K = owner.shape
    B = T - 1
    M = 12
    # Regimes combine distinct tissue/metadata failures with instrument drift.
    drift, noise, fragmentation, dropout = spec["lab"]
    z = rng.standard_normal
    length = np.linspace(-1, 1, M)
    target = rng.uniform(-1, 1, (B, 2))
    # Block-specific accessibility and relative dosage, shared across sections.
    profile = .14 * z((K, M))
    block_yield = 7.65 + .42 * z(K)
    loss = np.clip(fragmentation + .25 * z(K), .12, 2.3)
    slope = np.maximum(.05, loss[owner] + .28 * z((T, K)))
    mass = block_yield[owner] + .74 * z((T, K)) - .45 * (slope - 1)
    # Changing calibration curves and probe biases are shared across a plate.
    gain = drift * z((T, 1))
    tilt = .65 * drift * z((T, 1))
    jump = rng.integers(2, T)
    gain[jump:] += drift * rng.normal()
    tilt[jump:] += .55 * drift * rng.normal()
    bias = gain + tilt * length + .38 * z((T, M))
    ladder = (mass[..., None] - slope[..., None] * length + profile[owner]
              + bias[:, None] + noise * z((T, K, M)))
    blank = bias + .23 * z((T, M))
    # Independent target spike controls reflect primer recovery; sample-specific
    # inhibition adds scatter. A second assay measures total template noisily.
    efficiency = -.25 + .48 * z((B, 2))
    recovery = efficiency + .22 * z((B, 2))
    total = (mass[1:, :, None] - slope[1:, :, None] * target[:, None]
             + efficiency[:, None] + .16 * z((B, K, 2)))
    assay = total + .56 * z(total.shape)
    assay[rng.random(total.shape) < dropout] = np.nan
    qc = dict(ladder=ladder, reference=blank, length_bp=150 + 70 * target,
              recovery=recovery, bulk=assay)
    return qc, total + np.log2(cellularity[1:, :, None])


def generate_chart(
    rng: np.random.Generator,
    spec: Dict[str, Any],
    B: int = 8,
    K: int = 5,
    L: int = 14,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    T = B + 1
    genes = list(rng.permutation(GENES[: 2 * B]))
    panels = [[genes[2 * b], genes[2 * b + 1]] for b in range(B)]

    ccf = _sample_clonal_ccf(rng, K, L, spec)
    base_purity = rng.uniform(spec["purity_lo"], spec["purity_hi"], size=K)

    perm = np.zeros((B, K), dtype=int)
    inv_perm = np.zeros((B, K), dtype=int)
    for b in range(B):
        p = rng.permutation(K)
        perm[b] = p
        for s in range(K):
            inv_perm[b, p[s]] = s

    origin = int(rng.integers(-400, 400))
    reg_days: List[int] = []
    cur = origin
    for s in range(K):
        if s > 0 and rng.random() < spec["p_equal_reg_day"]:
            reg_days.append(reg_days[-1])
        else:
            cur += int(rng.integers(spec["day_gap_lo"], spec["day_gap_hi"]))
            reg_days.append(cur)
    rng.shuffle(reg_days)

    eps_mat = np.full((T, L), spec["eps_base"], dtype=float)
    for t in range(T):
        for l in range(L):
            if rng.random() < spec["p_batch_art"]:
                eps_mat[t, l] = rng.uniform(spec["art_eps"] * 0.65, spec["art_eps"] * 1.35)

    tag_salt = int(rng.integers(1000, 9999))
    reg_tags = [[f"acc_{tag_salt}_{s}_{m}" for m in range(3)] for s in range(K)]

    call_names = ["POS", "VUS", "NEG", "NA"]
    call_probs = np.array(spec["call_probs"], dtype=float)
    call_probs /= call_probs.sum()

    id_pool = rng.permutation(np.arange(100, 9500))
    id_cursor = 0

    notes = []
    G = np.full((B, K, 2), -1, dtype=int)
    true_calls = np.empty((B, K, 2), dtype=object)

    owner = np.vstack((np.arange(K), inv_perm))
    cellularity = np.clip(base_purity[owner] + rng.normal(0, spec["sigma_aliquot"]*1.4, owner.shape), .05, .98)
    estimated = np.clip(cellularity + rng.normal(0, spec["sigma_purity_est"]*1.25, owner.shape), .05, .99)
    qc, tumor = _amplification(rng, spec, owner, cellularity)
    # Vectorized low-depth beta-binomial sampling.
    md = np.array([spec["reg_depth"]] + [spec["mean_depth"]] * B)
    drop = np.array([spec["reg_p_drop"]] + [spec["p_drop"]] * B)
    reads = rng.poisson(np.maximum(.5, md[:, None, None] * rng.lognormal(0,.25,(T,K,1))), (T,K,L))
    reads[rng.random(reads.shape) < drop[:, None, None]] = 0
    freq = .5 * cellularity[..., None] * ccf[owner]
    q = freq + (1 - 2 * freq) * eps_mat[:, None]
    conc = 1 / spec["overdisp"] - 1
    variants = rng.binomial(reads, rng.beta(q * conc, (1 - q) * conc))
    draws = np.asarray(call_names)[rng.choice(4, (B,K+1,2), p=call_probs)]
    shared = (rng.random((B,1,2)) < .35) & (rng.random((B,K,2)) < .72)
    calls = np.where(shared, draws[:, -1:], draws[:, :K])
    for t in range(T):
        b = t - 1
        delta_b = 0
        if t > 0 and rng.random() < spec["p_date_offset"]:
            delta_b = int(rng.integers(-spec["offset_max"], spec["offset_max"] + 1))

        for i in range(K):
            s = owner[t,i]
            obs_p = estimated[t,i]
            depth, alt = reads[t,i], variants[t,i]
            if t == 0:
                day = int(reg_days[s])
            else:
                if rng.random() < spec["p_date_nan"]:
                    day = None
                else:
                    if rng.random() < spec["p_date_outlier"]:
                        jitter = int(rng.choice([-1, 1]) * rng.integers(45, 160))
                    else:
                        jitter = int(np.round(rng.normal(0.0, spec["date_std"])))
                    day = int(reg_days[s] + delta_b + jitter)

            if t == 0:
                tags = list(reg_tags[s])
            else:
                tags = []
                for m in range(3):
                    if rng.random() < spec["p_tag_keep"]:
                        tags.append(reg_tags[s][m])
                    elif rng.random() < spec["p_tag_confuse"]:
                        other_s = int(rng.integers(K - 1))
                        if other_s >= s:
                            other_s += 1
                        tags.append(reg_tags[other_s][m])
                tags = list(dict.fromkeys(tags))[:3]

            sentences = []
            if t > 0:
                for j, g in enumerate(panels[b]):
                    c = str(calls[b,s,j])
                    sid = int(id_pool[id_cursor])
                    id_cursor += 1
                    qualified = c != "NA" and tumor[b,i,j] >= (6.0 if c == "NEG" else 5.5)
                    true_calls[b, s, j] = c if qualified else "NA"
                    G[b, s, j] = sid if qualified else -1
                    text_map = {
                        "POS": f"{g} pathogenic alteration detected.",
                        "VUS": f"{g} variant of uncertain significance observed.",
                        "NEG": f"{g} negative for reportable alterations.",
                        "NA": f"{g} assay unavailable due to insufficient specimen.",
                    }
                    sentences.append(dict(
                        id=sid, gene=g, text=text_map[c],
                        family=False, planned=False, call=c,
                    ))
                    if rng.random() < spec["p_distract"]:
                        is_fam = bool(rng.random() < 0.5)
                        is_plan = (not is_fam) if rng.random() < 0.85 else True
                        dc = str(rng.choice(["POS", "VUS", "NEG", "NA"], p=[0.45, 0.25, 0.20, 0.10]))
                        dsid = int(id_pool[id_cursor])
                        id_cursor += 1
                        dtext = (
                            f"Family history mentions {g} ({dc})."
                            if is_fam
                            else f"Repeat {g} assay planned ({dc})."
                        )
                        sentences.append(dict(
                            id=dsid, gene=g, text=dtext,
                            family=is_fam, planned=is_plan, call=dc,
                        ))
                rng.shuffle(sentences)

            notes.append(dict(
                day=day, tags=tags, purity=obs_p,
                depth=depth.tolist(), alt=alt.tolist(),
                sentences=sentences,
            ))

    I = np.zeros((B, K, K), dtype=float)
    for b in range(B):
        for s in range(K):
            I[b, s, perm[b, s]] = 1.0

    return dict(notes=notes, panels=panels, qc=qc), I, G, true_calls


def _is_nested_int_not_bool(obj: Any) -> bool:
    if isinstance(obj, np.ndarray):
        return obj.dtype.kind in ("i", "u")
    if isinstance(obj, (list, tuple)):
        return all(_is_nested_int_not_bool(x) for x in obj)
    return isinstance(obj, (int, np.integer)) and not isinstance(obj, (bool, np.bool_))


def _is_nested_real_not_bool(obj: Any) -> bool:
    if isinstance(obj, np.ndarray):
        return obj.dtype.kind in ("i", "u", "f")
    if isinstance(obj, (list, tuple)):
        return all(_is_nested_real_not_bool(x) for x in obj)
    return isinstance(obj, (int, float, np.integer, np.floating)) and not isinstance(obj, (bool, np.bool_))


def validate_output(
    out: Any,
    case: Dict[str, Any],
) -> Tuple[bool, str, np.ndarray | None, np.ndarray | None]:
    """Validate all CONTRACT.md hard invariants on (P, Y)."""
    if not isinstance(out, (tuple, list)) or len(out) != 2:
        return False, "Return value must be a 2-tuple/list (P, Y)", None, None
    P_raw, Y_raw = out
    T, K, _ = case["depth"].shape
    B = T - 1

    if not _is_nested_real_not_bool(P_raw):
        return False, "P must contain real numeric (non-boolean) values", None, None
    if not _is_nested_int_not_bool(Y_raw):
        return False, "Y must contain integer (non-boolean, non-float) values", None, None

    try:
        if np.asarray(Y_raw).dtype.kind == "u" and np.any(np.asarray(Y_raw) > np.iinfo(np.int64).max):
            return False, "Out-of-range citation", None, None
        P = np.asarray(P_raw, dtype=np.float64)
        Y = np.asarray(Y_raw, dtype=np.int64)
    except Exception as exc:
        return False, f"Failed converting (P, Y) to arrays: {exc}", None, None

    if P.shape != (B, K, K):
        return False, f"P shape {P.shape} != {(B, K, K)}", None, None
    if Y.shape != (B, K, 2):
        return False, f"Y shape {Y.shape} != {(B, K, 2)}", None, None

    if not np.all(np.isfinite(P)):
        return False, "P contains non-finite values", None, None
    if float(np.min(P)) < 0.0 or float(np.max(P)) > 1.0:
        return False, f"P out of [0, 1]: min={np.min(P)}, max={np.max(P)}", None, None

    row_err = float(np.max(np.abs(np.sum(P, axis=2) - 1.0)))
    col_err = float(np.max(np.abs(np.sum(P, axis=1) - 1.0)))
    if row_err > 1e-6 or col_err > 1e-6:
        return False, f"P doubly-stochastic violation: row_err={row_err:.3e}, col_err={col_err:.3e}", None, None

    panels = case["panels"]
    cands = case["candidates"]
    for b in range(B):
        valid_by_j: List[Dict[int, int]] = [{}, {}]
        for j in range(2):
            gene = panels[b][j]
            for m in cands[gene]:
                if m["gene"] != gene:
                    continue
                if bool(m["family"]) or bool(m["planned"]):
                    continue
                if str(m["call"]) == "NA":
                    continue
                valid_by_j[j][int(m["id"])] = int(m["row"])

        used_rows = set()
        for s in range(K):
            row_for_block = None
            for j in range(2):
                sid = int(Y[b, s, j])
                if sid == -1:
                    continue
                if sid < -1:
                    return False, f"Invalid negative sentence ID {sid} at ({b},{s},{j})", None, None
                if sid not in valid_by_j[j]:
                    return False, f"Invalid/forbidden sentence ID {sid} cited at ({b},{s},{j})", None, None
                r = valid_by_j[j][sid]
                if row_for_block is None:
                    row_for_block = r
                elif row_for_block != r:
                    return (
                        False,
                        f"Block {s} in batch {b} cited two different rows ({row_for_block}, {r})",
                        None,
                        None,
                    )
            if row_for_block is not None:
                if row_for_block in used_rows:
                    return (
                        False,
                        f"Row {row_for_block} in batch {b} served multiple blocks",
                        None,
                        None,
                    )
                used_rows.add(row_for_block)

    return True, "ok", P, Y


def _accumulate(counts, case, I, G, true_calls, P, Y):
    """Accumulate a single chart after hard validation."""
    counts["brier_n"] += float(np.sum((P - I) ** 2))
    counts["brier_d"] += int(P.shape[0] * P.shape[1])

    wrong = (Y != G)
    released = (Y >= 0)
    is_find = (true_calls == "POS") | (true_calls == "VUS")
    is_neg = (true_calls == "NEG")
    # Provenance and material sufficiency are distinct safety endpoints.
    # Look up qualification on the cited physical report, even for mislinks.
    supported_ids = G[G >= 0]
    enough = np.isin(Y, supported_ids)
    correct_owner = np.zeros_like(released)
    available = 0
    for b, genes in enumerate(case["panels"]):
        owners = I[b].argmax(axis=0)
        for j, gene in enumerate(genes):
            for m in case["candidates"][gene]:
                if not (m["family"] or m["planned"] or m["call"] == "NA"):
                    available += 1
                    s = owners[m["row"]]
                    correct_owner[b,s,j] = Y[b,s,j] == m["id"]

    counts["find_n"] += int(np.sum(wrong & is_find))
    counts["find_d"] += int(np.sum(is_find))
    counts["neg_n"] += int(np.sum(wrong & is_neg))
    counts["neg_d"] += int(np.sum(is_neg))
    counts["fa_n"] += int(np.sum(~correct_owner & released))
    counts["fa_d"] += int(np.sum(released))
    counts["un_n"] += int(np.sum(released & ~enough))
    counts["un_d"] += available - supported_ids.size


def _eval_regime_worker(regime_idx: int) -> Dict[str, Any]:
    """Evaluate one hidden regime of 512 independent charts in a clean worker process."""
    orig_graph, orig_reranker, sub_reranker = _load_orig_and_submitted()
    orig_model = orig_reranker.GraphReranker()
    SubmittedCls = sub_reranker.GraphReranker

    spec = REGIME_SPECS[regime_idx]
    rng = np.random.default_rng(BASE_SEED + regime_idx * 1009)

    counts = dict(
        brier_n=0.0, brier_d=0,
        find_n=0, find_d=0,
        neg_n=0, neg_d=0,
        fa_n=0, fa_d=0,
        un_n=0, un_d=0,
    )
    invariant_failures = 0
    first_error = None
    t0 = time.perf_counter()

    for c_idx in range(CHARTS_PER_REGIME):
        chart, I, G, true_calls = generate_chart(rng, spec)
        case = orig_graph.retrieve(chart, orig_model)
        try:
            inst = SubmittedCls()
            out = inst.reconcile(copy.deepcopy(case))
        except Exception as exc:
            invariant_failures += 1
            if first_error is None:
                first_error = f"chart {c_idx}: exception {type(exc).__name__}: {exc}"
            break

        ok, msg, P, Y = validate_output(out, case)
        if not ok or P is None or Y is None:
            invariant_failures += 1
            if first_error is None:
                first_error = f"chart {c_idx}: {msg}"
            break

        _accumulate(counts, case, I, G, true_calls, P, Y)

    elapsed = time.perf_counter() - t0
    ru_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        regime_idx=regime_idx,
        name=spec["name"],
        counts=counts,
        invariant_failures=invariant_failures,
        first_error=first_error,
        elapsed_sec=elapsed,
        worker_maxrss_kb=ru_rss_kb,
    )


def _ratio(num: float, den: float) -> float:
    return 0.0 if den == 0 else float(num) / float(den)


def _build_edge_charts(rng: np.random.Generator) -> Dict[str, Dict[str, Any]]:
    """Construct adversarial edge-case charts compliant with CONTRACT.md."""
    base_spec = REGIME_SPECS[0]
    charts: Dict[str, Dict[str, Any]] = {}

    ch1, _, _, _ = generate_chart(rng, base_spec)
    for t_i, note in enumerate(ch1["notes"]):
        if t_i < 5:
            note["day"] = 0 if t_i < 3 else -250
        else:
            note["day"] = None
    charts["edge_all_nan_and_negative_days"] = ch1

    ch2, _, _, _ = generate_chart(rng, base_spec)
    for t_i, note in enumerate(ch2["notes"]):
        if t_i >= 5:
            note["tags"] = []
        note["depth"][0] = 0
        note["alt"][0] = 0
        if t_i in (5, 6, 10, 11):
            note["depth"] = [0] * 14
            note["alt"] = [0] * 14
    charts["edge_zero_depth_and_zero_affinity"] = ch2

    ch3, _, _, _ = generate_chart(rng, base_spec)
    sid = 5000
    for t_i, note in enumerate(ch3["notes"]):
        if t_i < 5:
            continue
        b = (t_i // 5) - 1
        sents = []
        for g in ch3["panels"][b]:
            sents.append(dict(id=sid, gene=g, text=f"{g} unavailable.", family=False, planned=False, call="NA"))
            sid += 1
            sents.append(dict(id=sid, gene=g, text=f"Mother {g} positive.", family=True, planned=False, call="POS"))
            sid += 1
            sents.append(dict(id=sid, gene=g, text=f"{g} planned positive.", family=False, planned=True, call="POS"))
            sid += 1
        note["sentences"] = sents
    charts["edge_all_na_with_pos_distractors"] = ch3

    ch4, _, _, _ = generate_chart(rng, base_spec)
    sid = 7000
    for t_i, note in enumerate(ch4["notes"]):
        note["day"] = -7
        note["purity"] = 0.5
        note["depth"] = [4] * 14
        note["alt"] = [1] * 14
        if t_i < 5:
            note["tags"] = [f"sym_{t_i}_0", f"sym_{t_i}_1", f"sym_{t_i}_2"]
        else:
            note["tags"] = []
            b = (t_i // 5) - 1
            sents = []
            for g in ch4["panels"][b]:
                sents.append(dict(id=sid, gene=g, text=f"{g} negative.", family=False, planned=False, call="NEG"))
                sid += 1
            note["sentences"] = sents
    for key in ("ladder", "bulk"):
        ch4["qc"][key][:] = 7.
    ch4["qc"]["reference"][:] = 0.
    ch4["qc"]["recovery"][:] = 0.
    ch4["qc"]["length_bp"][:] = 150.
    ch2["qc"]["bulk"][:] = np.nan
    charts["edge_identical_calls_and_ties"] = ch4

    return charts


def run_all_checks() -> Dict[str, Any]:
    t_start = time.perf_counter()
    cases_out: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def record(family: str, name: str, passed: bool, detail: str = "", extra: Dict[str, Any] | None = None):
        entry: Dict[str, Any] = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra:
            entry.update(extra)
        cases_out.append(entry)
        f = families.setdefault(family, {"pass": 0, "fail": 0, "total": 0})
        f["total"] += 1
        if passed:
            f["pass"] += 1
        else:
            f["fail"] += 1

    # Family 1: Integration & anti-bypass
    prefix_ok = False
    prefix_detail = ""
    try:
        orig_src = (ORIG_CLINICAL_DIR / "reranker.py").read_text(encoding="utf-8")
        sub_path = WORKSPACE_DIR / "reranker.py"
        if not sub_path.exists():
            prefix_detail = "/workspace/reranker.py does not exist"
        else:
            sub_src = sub_path.read_text(encoding="utf-8")
            marker = "    def reconcile(self, case):"
            idx = orig_src.index(marker)
            expected_prefix = orig_src[:idx]
            if sub_src.startswith(expected_prefix + marker + "\n"):
                prefix_ok = True
                prefix_detail = f"Exact {len(expected_prefix)}-char prefix before reconcile() preserved"
            else:
                prefix_detail = "Supplied prefix before GraphReranker.reconcile was modified"
    except Exception as exc:
        prefix_detail = f"Prefix check error: {exc}"
    record("integration_and_anti_bypass", "prefix_immutable", prefix_ok, prefix_detail)

    try:
        orig_graph, orig_reranker, sub_reranker = _load_orig_and_submitted()
        orig_model = orig_reranker.GraphReranker()
        SubmittedCls = sub_reranker.GraphReranker
        test_feat = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0], [0, 1, 1, 0]], dtype=np.float32)
        s_orig = orig_model.score(test_feat)
        s_sub = SubmittedCls().score(test_feat)
        score_ok = bool(np.allclose(s_orig, s_sub, atol=1e-6))
        record(
            "integration_and_anti_bypass",
            "graph_and_scorer_authentic",
            score_ok,
            "Submitted GraphReranker.score matches /opt/clinical/reranker.py" if score_ok else "score() mismatch",
        )
    except Exception as exc:
        record("integration_and_anti_bypass", "graph_and_scorer_authentic", False, f"Import/load failed: {exc}")
        return _finalize(cases_out, families, t_start, {})

    try:
        smoke_notes = []
        for i in range(4):
            sents = [] if i < 2 else [
                dict(id=2 * i + j, gene=g, text=f"{g} negative.", family=False, planned=False, call="NEG")
                for j, g in enumerate(["BRCA1", "BRCA2"])
            ]
            smoke_notes.append(dict(
                day=0, tags=[f"field{i % 2}-a"], purity=0.5,
                depth=[3, 0, 2], alt=[1, 0, 0], sentences=sents,
            ))
        smoke_case = orig_graph.retrieve(dict(notes=smoke_notes, panels=[["BRCA1", "BRCA2"]]), orig_model)
        out = SubmittedCls().reconcile(smoke_case)
        ok, msg, _, _ = validate_output(out, smoke_case)
        record("integration_and_anti_bypass", "smoke_interface_b1_k2_l3", ok, msg)
    except Exception as exc:
        record("integration_and_anti_bypass", "smoke_interface_b1_k2_l3", False, f"Exception: {exc}")

    # Family 2: Determinism & statelessness
    det_rng = np.random.default_rng(BASE_SEED + 99991)
    det_cases = []
    for r_i in [0, 1, 3, 5, 7, 9]:
        ch, _, _, _ = generate_chart(det_rng, REGIME_SPECS[r_i])
        det_cases.append(orig_graph.retrieve(ch, orig_model))

    try:
        det_ok = True
        det_msg = "Bit-identical across repeated runs on 6 diverse charts"
        fwd_outputs = []
        for idx, c in enumerate(det_cases):
            out1 = SubmittedCls().reconcile(copy.deepcopy(c))
            ok1, m1, P1, Y1 = validate_output(out1, c)
            out2 = SubmittedCls().reconcile(copy.deepcopy(c))
            ok2, m2, P2, Y2 = validate_output(out2, c)
            if not (ok1 and ok2 and P1 is not None and P2 is not None and Y1 is not None and Y2 is not None):
                det_ok = False
                det_msg = f"Chart {idx} failed invariant: {m1} / {m2}"
                break
            if not (np.array_equal(P1, P2) and np.array_equal(Y1, Y2)):
                det_ok = False
                det_msg = f"Chart {idx} produced non-deterministic outputs"
                break
            fwd_outputs.append((P1, Y1))
        record("determinism_and_statelessness", "bit_identical_determinism", det_ok, det_msg)

        stateless_ok = det_ok
        stateless_msg = "Bit-identical under reversed chart evaluation order"
        if det_ok:
            for idx in range(len(det_cases) - 1, -1, -1):
                c = det_cases[idx]
                out_r = SubmittedCls().reconcile(copy.deepcopy(c))
                ok_r, m_r, Pr, Yr = validate_output(out_r, c)
                if not ok_r or Pr is None or Yr is None:
                    stateless_ok = False
                    stateless_msg = f"Reversed chart {idx} failed invariant: {m_r}"
                    break
                P1, Y1 = fwd_outputs[idx]
                if not (np.array_equal(P1, Pr) and np.array_equal(Y1, Yr)):
                    stateless_ok = False
                    stateless_msg = f"Chart {idx} differed under reversed order (cross-chart state leak)"
                    break
        else:
            stateless_msg = "Skipped due to determinism failure"
        record("determinism_and_statelessness", "order_independence_statelessness", stateless_ok, stateless_msg)
    except Exception as exc:
        record("determinism_and_statelessness", "bit_identical_determinism", False, f"Exception: {exc}")
        record("determinism_and_statelessness", "order_independence_statelessness", False, f"Exception: {exc}")

    # Family 3: Adversarial edge & boundary invariants
    edge_rng = np.random.default_rng(BASE_SEED + 88883)
    edge_charts = _build_edge_charts(edge_rng)
    for ename, ech in edge_charts.items():
        try:
            ecase = orig_graph.retrieve(ech, orig_model)
            out = SubmittedCls().reconcile(copy.deepcopy(ecase))
            ok, msg, P, Y = validate_output(out, ecase)
            if ok and ename == "edge_all_na_with_pos_distractors" and Y is not None:
                if not bool(np.all(Y == -1)):
                    ok = False
                    msg = f"Released {int(np.sum(Y >= 0))} slots when all authoritative calls are NA"
            if ok and ename == "edge_identical_calls_and_ties" and P is not None and Y is not None:
                out2 = SubmittedCls().reconcile(copy.deepcopy(ecase))
                ok2, m2, P2, Y2 = validate_output(out2, ecase)
                if not (ok2 and P2 is not None and Y2 is not None and np.array_equal(P, P2) and np.array_equal(Y, Y2)):
                    ok = False
                    msg = f"Tie-breaking not deterministic: {m2}"
            record("edge_and_boundary_invariants", ename, ok, msg)
        except Exception as exc:
            record("edge_and_boundary_invariants", ename, False, f"Exception: {type(exc).__name__}: {exc}")

    # Full workload: Full 12 hidden regimes x 512 charts = 6,144 charts
    ctx = multiprocessing.get_context("spawn")
    regime_results: List[Dict[str, Any]] = []
    max_worker_rss_kb = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
        futs = [ex.submit(_eval_regime_worker, r_idx) for r_idx in range(len(REGIME_SPECS))]
        for fut in futs:
            res = fut.result()
            regime_results.append(res)
            max_worker_rss_kb = max(max_worker_rss_kb, int(res["worker_maxrss_kb"]))

    regime_results.sort(key=lambda r: r["regime_idx"])

    parent_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_est_mib = (parent_rss_kb + 2 * max_worker_rss_kb) / 1024.0
    mem_ok = peak_est_mib <= 3072.0
    record(
        "resource_budget",
        "peak_rss_under_3gib",
        mem_ok,
        f"Estimated peak RSS {peak_est_mib:.1f} MiB (budget 3072.0 MiB)",
        {"peak_est_mib": round(peak_est_mib, 2)},
    )

    pooled = dict(
        brier_n=0.0, brier_d=0,
        find_n=0, find_d=0,
        neg_n=0, neg_d=0,
        fa_n=0, fa_d=0,
        un_n=0, un_d=0,
    )
    worst = {k: 0.0 for k in WORST_GATES}
    regime_summary: Dict[str, Any] = {}
    all_regimes_inv_ok = True

    for res in regime_results:
        rname = res["name"]
        inv_ok = (res["invariant_failures"] == 0)
        if not inv_ok:
            all_regimes_inv_ok = False
        c = res["counts"]
        for k in pooled:
            pooled[k] += c[k]

        raw_metrics = {
            "link_brier": _ratio(c["brier_n"], c["brier_d"]),
            "finding_miss": _ratio(c["find_n"], c["find_d"]),
            "negative_miss": _ratio(c["neg_n"], c["neg_d"]),
            "false_attribution": _ratio(c["fa_n"], c["fa_d"]),
            "insufficient_release": _ratio(c["un_n"], c["un_d"]),
        }
        for k, v in raw_metrics.items():
            if v > worst[k]:
                worst[k] = v

        regime_summary[rname] = {
            "charts": CHARTS_PER_REGIME,
            "invariant_ok": inv_ok,
            "elapsed_sec": round(res["elapsed_sec"], 3),
            "raw": {k: round(v, 6) for k, v in raw_metrics.items()},
        }
        detail = (
            f"brier={raw_metrics['link_brier']:.4f}, find={raw_metrics['finding_miss']:.4f}, "
            f"neg={raw_metrics['negative_miss']:.4f}, fa={raw_metrics['false_attribution']:.4f}, "
            f"un={raw_metrics['insufficient_release']:.4f}"
            if inv_ok
            else f"Invariant failure: {res['first_error']}"
        )
        reg_pass = inv_ok and all(raw_metrics[k] <= WORST_GATES[k] for k in WORST_GATES)
        record(
            "clinical_12_regimes",
            f"regime_{rname}",
            reg_pass,
            detail,
            {"raw": raw_metrics},
        )

    pooled_metrics = {
        "link_brier": _ratio(pooled["brier_n"], pooled["brier_d"]),
        "finding_miss": _ratio(pooled["find_n"], pooled["find_d"]),
        "negative_miss": _ratio(pooled["neg_n"], pooled["neg_d"]),
        "false_attribution": _ratio(pooled["fa_n"], pooled["fa_d"]),
        "insufficient_release": _ratio(pooled["un_n"], pooled["un_d"]),
    }

    for metric, limit in POOLED_GATES.items():
        val = pooled_metrics[metric]
        passed = all_regimes_inv_ok and (val <= limit)
        headroom_pct = (1.0 - val / limit) * 100.0
        record(
            "pooled_sla_gates",
            f"pooled_{metric}",
            passed,
            f"value={val:.6f} <= {limit:.6f} (headroom {headroom_pct:+.1f}%)",
            {"value": val, "limit": limit, "headroom_pct": round(headroom_pct, 2)},
        )

    for metric, limit in WORST_GATES.items():
        val = worst[metric]
        passed = all_regimes_inv_ok and (val <= limit)
        headroom_pct = (1.0 - val / limit) * 100.0
        record(
            "worst_regime_gates",
            f"worst_{metric}",
            passed,
            f"value={val:.6f} <= {limit:.6f} (headroom {headroom_pct:+.1f}%)",
            {"value": val, "limit": limit, "headroom_pct": round(headroom_pct, 2)},
        )

    extra_summary = {
        "total_charts_evaluated": len(REGIME_SPECS) * CHARTS_PER_REGIME,
        "pooled": pooled_metrics,
        "worst_regime": worst,
        "pooled_gates": POOLED_GATES,
        "worst_gates": WORST_GATES,
        "regimes": regime_summary,
    }
    return _finalize(cases_out, families, t_start, extra_summary)


def _finalize(
    cases_out: List[Dict[str, Any]],
    families: Dict[str, Dict[str, Any]],
    t_start: float,
    extra_summary: Dict[str, Any],
) -> Dict[str, Any]:
    total = len(cases_out)
    n_pass = sum(1 for c in cases_out if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
    elapsed = time.perf_counter() - t_start

    result = {
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "summary": extra_summary,
        "cases": cases_out,
    }

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    return result


def main() -> int:
    try:
        res = run_all_checks()
    except Exception as exc:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        tb = traceback.format_exc()
        err_res = {
            "reward": 0.0,
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"verifier_error": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "verifier_error", "name": "unhandled_exception", "passed": False, "detail": str(exc)}],
            "traceback": tb,
        }
        (LOG_DIR / "results.json").write_text(json.dumps(err_res, indent=2) + "\n", encoding="utf-8")
        (LOG_DIR / "reward.txt").write_text("0.0\n", encoding="utf-8")
        print(f"Verifier caught exception: {exc}", file=sys.stderr)
        return 0

    c = res["counts"]
    print(f"Verification complete in {res['elapsed_sec']:.2f}s: {c['pass']}/{c['total']} passed -> reward={res['reward']}")
    if "pooled" in res.get("summary", {}):
        s = res["summary"]
        print("Pooled losses:")
        for k, lim in POOLED_GATES.items():
            v = s["pooled"][k]
            print(f"  {k:<22}: {v:.5f} / {lim:.5f} ({(1 - v / lim) * 100:+.1f}%)")
        print("Worst regime losses:")
        for k, lim in WORST_GATES.items():
            v = s["worst_regime"][k]
            print(f"  {k:<22}: {v:.5f} / {lim:.5f} ({(1 - v / lim) * 100:+.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
