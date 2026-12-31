#!/usr/bin/env python3
"""Independent hidden verifier for specimen-linked molecular evidence retrieval.

Strictly enforces CONTRACT.md:
- Prefix immutability of /workspace/reranker.py against /opt/clinical/reranker.py
- Authentic graph building & affinity scoring via /opt/clinical/graph.py and /opt/clinical/reranker.py
- Fresh default GraphReranker() instance per chart
- Determinism, statelessness (order independence), and adversarial edge-case hard invariants
- Peak memory budget (<= 3 GiB)
- 12 hidden clinical regimes x 512 independent charts (6,144 charts total, B=8, K=5, L=14)
- Exact unrounded pooled and max-adjusted-regime checks across all 5 clinical/calibration losses
"""
from __future__ import annotations

import concurrent.futures
import copy
import importlib.util
import json
import math
import multiprocessing
import os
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
    "link_brier": 0.162,
    "finding_miss": 0.156,
    "negative_miss": 0.155,
    "false_attribution": 0.072,
    "unsupported_release": 0.049,
}

MAX_ADJ_GATES = {
    "link_brier": 0.182,
    "finding_miss": 0.171,
    "negative_miss": 0.175,
    "false_attribution": 0.088,
    "unsupported_release": 0.069,
}

CHARTS_PER_REGIME = 512
REDUCED_IDENTIFIABILITY_DIVISOR = 1.16
BASE_SEED = 20260719

# 12 hidden clinical oncology regimes (9 raw + 3 reduced molecular identifiability)
REGIME_SPECS: List[Dict[str, Any]] = [
    # --- 9 raw regimes ---
    dict(
        name="baseline_mixed", adjusted=False,
        mean_depth=5.95, reg_depth=5.55, p_drop=0.15, reg_p_drop=0.16,
        purity_lo=0.30, purity_hi=0.68, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.020, p_batch_art=0.10, art_eps=0.15, overdisp=0.02,
        p_truncal=0.25, p_absent=0.07, ccf_lo=0.70, ccf_hi=1.0, min_diff_loci=2,
        p_date_nan=0.24, date_std=3.85, p_date_offset=0.45, offset_max=20,
        p_date_outlier=0.06, p_equal_reg_day=0.25,
        p_tag_keep=0.195, p_tag_confuse=0.12,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
    dict(
        name="batch_date_offsets", adjusted=False,
        mean_depth=5.55, reg_depth=5.15, p_drop=0.155, reg_p_drop=0.165,
        purity_lo=0.295, purity_hi=0.675, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.0205, p_batch_art=0.09, art_eps=0.14, overdisp=0.02,
        p_truncal=0.255, p_absent=0.07, ccf_lo=0.70, ccf_hi=1.0, min_diff_loci=2,
        p_date_nan=0.14, date_std=2.95, p_date_offset=0.92, offset_max=45,
        p_date_outlier=0.055, p_equal_reg_day=0.21,
        p_tag_keep=0.175, p_tag_confuse=0.125,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.40,
    ),
    dict(
        name="missing_and_noisy_dates", adjusted=False,
        mean_depth=6.50, reg_depth=6.10, p_drop=0.14, reg_p_drop=0.15,
        purity_lo=0.315, purity_hi=0.695, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.019, p_batch_art=0.09, art_eps=0.14, overdisp=0.02,
        p_truncal=0.245, p_absent=0.06, ccf_lo=0.72, ccf_hi=1.0, min_diff_loci=2,
        p_date_nan=0.55, date_std=6.5, p_date_offset=0.45, offset_max=25,
        p_date_outlier=0.15, p_equal_reg_day=0.45,
        p_tag_keep=0.225, p_tag_confuse=0.115,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.40,
    ),
    dict(
        name="accession_confusion_swaps", adjusted=False,
        mean_depth=6.60, reg_depth=6.20, p_drop=0.14, reg_p_drop=0.145,
        purity_lo=0.315, purity_hi=0.695, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.0185, p_batch_art=0.09, art_eps=0.14, overdisp=0.02,
        p_truncal=0.245, p_absent=0.06, ccf_lo=0.72, ccf_hi=1.0, min_diff_loci=2,
        p_date_nan=0.21, date_std=3.65, p_date_offset=0.45, offset_max=20,
        p_date_outlier=0.05, p_equal_reg_day=0.23,
        p_tag_keep=0.19, p_tag_confuse=0.225,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
    dict(
        name="accession_sparse_indirect", adjusted=False,
        mean_depth=6.30, reg_depth=5.80, p_drop=0.145, reg_p_drop=0.15,
        purity_lo=0.315, purity_hi=0.695, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.019, p_batch_art=0.09, art_eps=0.14, overdisp=0.02,
        p_truncal=0.245, p_absent=0.06, ccf_lo=0.72, ccf_hi=1.0, min_diff_loci=2,
        p_date_nan=0.21, date_std=3.65, p_date_offset=0.45, offset_max=20,
        p_date_outlier=0.05, p_equal_reg_day=0.23,
        p_tag_keep=0.10, p_tag_confuse=0.06,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
    dict(
        name="correlated_batch_artifacts", adjusted=False,
        mean_depth=7.00, reg_depth=6.60, p_drop=0.135, reg_p_drop=0.14,
        purity_lo=0.32, purity_hi=0.70, sigma_aliquot=0.09, sigma_purity_est=0.09,
        eps_base=0.024, p_batch_art=0.23, art_eps=0.19, overdisp=0.03,
        p_truncal=0.245, p_absent=0.06, ccf_lo=0.71, ccf_hi=1.0, min_diff_loci=2,
        p_date_nan=0.23, date_std=3.7, p_date_offset=0.45, offset_max=20,
        p_date_outlier=0.05, p_equal_reg_day=0.23,
        p_tag_keep=0.205, p_tag_confuse=0.115,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
    dict(
        name="noisy_register_low_depth", adjusted=False,
        mean_depth=6.10, reg_depth=2.20, p_drop=0.145, reg_p_drop=0.45,
        purity_lo=0.305, purity_hi=0.685, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.020, p_batch_art=0.10, art_eps=0.15, overdisp=0.02,
        p_truncal=0.245, p_absent=0.065, ccf_lo=0.72, ccf_hi=1.0, min_diff_loci=2,
        p_date_nan=0.235, date_std=3.75, p_date_offset=0.45, offset_max=20,
        p_date_outlier=0.055, p_equal_reg_day=0.235,
        p_tag_keep=0.20, p_tag_confuse=0.12,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
    dict(
        name="high_na_and_distractors", adjusted=False,
        mean_depth=5.95, reg_depth=5.55, p_drop=0.15, reg_p_drop=0.16,
        purity_lo=0.30, purity_hi=0.68, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.020, p_batch_art=0.10, art_eps=0.15, overdisp=0.02,
        p_truncal=0.25, p_absent=0.07, ccf_lo=0.70, ccf_hi=1.0, min_diff_loci=2,
        p_date_nan=0.235, date_std=3.85, p_date_offset=0.45, offset_max=20,
        p_date_outlier=0.06, p_equal_reg_day=0.25,
        p_tag_keep=0.195, p_tag_confuse=0.12,
        call_probs=(0.15, 0.09, 0.34, 0.42), p_distract=0.85,
    ),
    dict(
        name="subclonal_high_finding", adjusted=False,
        mean_depth=6.60, reg_depth=6.20, p_drop=0.14, reg_p_drop=0.15,
        purity_lo=0.31, purity_hi=0.67, sigma_aliquot=0.085, sigma_purity_est=0.08,
        eps_base=0.0195, p_batch_art=0.10, art_eps=0.145, overdisp=0.025,
        p_truncal=0.245, p_absent=0.06, ccf_lo=0.535, ccf_hi=0.95, min_diff_loci=2,
        p_date_nan=0.23, date_std=3.7, p_date_offset=0.50, offset_max=22,
        p_date_outlier=0.055, p_equal_reg_day=0.23,
        p_tag_keep=0.20, p_tag_confuse=0.115,
        call_probs=(0.30, 0.16, 0.36, 0.18), p_distract=0.50,
    ),
    # --- 3 reduced molecular identifiability regimes (raw loss / 1.16) ---
    dict(
        name="low_tumor_fraction", adjusted=True,
        mean_depth=6.75, reg_depth=6.35, p_drop=0.135, reg_p_drop=0.145,
        purity_lo=0.195, purity_hi=0.43, sigma_aliquot=0.05, sigma_purity_est=0.055,
        eps_base=0.0175, p_batch_art=0.085, art_eps=0.135, overdisp=0.02,
        p_truncal=0.245, p_absent=0.06, ccf_lo=0.72, ccf_hi=1.0, min_diff_loci=2,
        p_date_nan=0.21, date_std=3.7, p_date_offset=0.45, offset_max=20,
        p_date_outlier=0.05, p_equal_reg_day=0.23,
        p_tag_keep=0.215, p_tag_confuse=0.115,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
    dict(
        name="damaged_archival_dna", adjusted=True,
        mean_depth=5.40, reg_depth=5.00, p_drop=0.215, reg_p_drop=0.245,
        purity_lo=0.295, purity_hi=0.655, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.0265, p_batch_art=0.16, art_eps=0.175, overdisp=0.025,
        p_truncal=0.245, p_absent=0.06, ccf_lo=0.72, ccf_hi=1.0, min_diff_loci=2,
        p_date_nan=0.21, date_std=3.7, p_date_offset=0.45, offset_max=20,
        p_date_outlier=0.05, p_equal_reg_day=0.23,
        p_tag_keep=0.215, p_tag_confuse=0.115,
        call_probs=(0.22, 0.13, 0.45, 0.20), p_distract=0.45,
    ),
    dict(
        name="limited_clonal_diversity", adjusted=True,
        mean_depth=6.00, reg_depth=5.60, p_drop=0.145, reg_p_drop=0.155,
        purity_lo=0.30, purity_hi=0.67, sigma_aliquot=0.07, sigma_purity_est=0.07,
        eps_base=0.0195, p_batch_art=0.095, art_eps=0.145, overdisp=0.02,
        p_truncal=0.46, p_absent=0.08, ccf_lo=0.70, ccf_hi=1.0, min_diff_loci=1,
        p_date_nan=0.21, date_std=3.7, p_date_offset=0.45, offset_max=20,
        p_date_outlier=0.05, p_equal_reg_day=0.23,
        p_tag_keep=0.205, p_tag_confuse=0.115,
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

    origin = int(rng.integers(-300, 300))
    reg_days: List[int] = []
    cur = origin
    for s in range(K):
        if s > 0 and rng.random() < spec["p_equal_reg_day"]:
            reg_days.append(reg_days[-1])
        else:
            cur += int(rng.integers(2, 16))
            reg_days.append(cur)
    rng.shuffle(reg_days)

    eps_mat = np.full((T, L), spec["eps_base"], dtype=float)
    for t in range(T):
        for l in range(L):
            if rng.random() < spec["p_batch_art"]:
                eps_mat[t, l] = rng.uniform(spec["art_eps"] * 0.65, spec["art_eps"] * 1.35)

    # Random opaque accession tokens per chart (3 distinct fields per block in register)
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

    for t in range(T):
        b = t - 1
        delta_b = 0
        if t > 0 and rng.random() < spec["p_date_offset"]:
            delta_b = int(rng.integers(-spec["offset_max"], spec["offset_max"] + 1))

        if t > 0:
            batch_block_calls = [[None, None] for _ in range(K)]
            for j in range(2):
                if rng.random() < 0.35:
                    shared_c = str(rng.choice(call_names, p=call_probs))
                    for s in range(K):
                        if rng.random() < 0.72:
                            batch_block_calls[s][j] = shared_c
                        else:
                            batch_block_calls[s][j] = str(rng.choice(call_names, p=call_probs))
                else:
                    for s in range(K):
                        batch_block_calls[s][j] = str(rng.choice(call_names, p=call_probs))

        for i in range(K):
            s = i if t == 0 else int(inv_perm[b, i])
            true_p = float(np.clip(base_purity[s] + rng.normal(0.0, spec["sigma_aliquot"]), 0.05, 0.98))
            obs_p = float(np.clip(true_p + rng.normal(0.0, spec["sigma_purity_est"]), 0.05, 0.99))

            md = spec["reg_depth"] if t == 0 else spec["mean_depth"]
            pd = spec["reg_p_drop"] if t == 0 else spec["p_drop"]
            aliquot_scale = float(rng.lognormal(0.0, 0.25))
            depth = np.zeros(L, dtype=int)
            alt = np.zeros(L, dtype=int)
            for l in range(L):
                if rng.random() < pd:
                    depth[l] = 0
                    alt[l] = 0
                else:
                    d = int(rng.poisson(max(0.5, md * aliquot_scale)))
                    depth[l] = d
                    if d > 0:
                        vaf = 0.5 * true_p * ccf[s, l]
                        eps = eps_mat[t, l]
                        q = float(np.clip(vaf * (1.0 - eps) + (1.0 - vaf) * eps, 1e-4, 1.0 - 1e-4))
                        if spec["overdisp"] > 0.0:
                            conc = (1.0 - spec["overdisp"]) / spec["overdisp"]
                            q_draw = float(rng.beta(max(1e-3, q * conc), max(1e-3, (1.0 - q) * conc)))
                            alt[l] = int(rng.binomial(d, q_draw))
                        else:
                            alt[l] = int(rng.binomial(d, q))

            if t == 0:
                day = int(reg_days[s])
            else:
                if rng.random() < spec["p_date_nan"]:
                    day = None
                else:
                    if rng.random() < spec["p_date_outlier"]:
                        jitter = int(rng.choice([-1, 1]) * rng.integers(15, 70))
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
                    c = batch_block_calls[s][j]
                    sid = int(id_pool[id_cursor])
                    id_cursor += 1
                    true_calls[b, s, j] = c
                    G[b, s, j] = -1 if c == "NA" else sid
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

    return dict(notes=notes, panels=panels), I, G, true_calls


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

    # Build lookup of allowed (non-family, non-planned, non-NA) candidate IDs per (b, j)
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
            out = inst.reconcile(case)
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

        counts["brier_n"] += float(np.sum((P - I) ** 2))
        counts["brier_d"] += int(P.shape[0] * P.shape[1])

        wrong = (Y != G)
        released = (Y >= 0)
        is_find = (true_calls == "POS") | (true_calls == "VUS")
        is_neg = (true_calls == "NEG")
        is_na = (G == -1)

        counts["find_n"] += int(np.sum(wrong & is_find))
        counts["find_d"] += int(np.sum(is_find))
        counts["neg_n"] += int(np.sum(wrong & is_neg))
        counts["neg_d"] += int(np.sum(is_neg))
        counts["fa_n"] += int(np.sum(wrong & released))
        counts["fa_d"] += int(np.sum(released))
        counts["un_n"] += int(np.sum(released & is_na))
        counts["un_d"] += int(np.sum(is_na))

    elapsed = time.perf_counter() - t0
    ru_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        regime_idx=regime_idx,
        name=spec["name"],
        adjusted=bool(spec["adjusted"]),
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

    # 1. All-NaN report dates, day 0 & negative register days, equal register dates
    ch1, _, _, _ = generate_chart(rng, base_spec)
    for t_i, note in enumerate(ch1["notes"]):
        if t_i < 5:
            note["day"] = 0 if t_i < 3 else -250
        else:
            note["day"] = None
    charts["edge_all_nan_and_negative_days"] = ch1

    # 2. Zero depth across entire loci & entire slices + zero surviving accession tags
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

    # 3. All authoritative mentions are NA, with POS family/planned distractors on every row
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

    # 4. Complete symmetry / ties (identical reads, dates, tags, calls)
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

    # ------------------------------------------------------------------
    # Family 1: Integration & anti-bypass
    # ------------------------------------------------------------------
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
            if sub_src.startswith(expected_prefix):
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
        # Verify authentic score() path on submitted default instance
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

    # Smoke interface chart (B=1, K=2, L=3)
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

    # ------------------------------------------------------------------
    # Family 2: Determinism & statelessness
    # ------------------------------------------------------------------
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

        # Reverse order check for statelessness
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

    # ------------------------------------------------------------------
    # Family 3: Adversarial edge & boundary invariants
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Family 4 & 5: Full 12 hidden regimes x 512 charts = 6,144 charts
    # ------------------------------------------------------------------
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

    # Peak memory check (parent + 2 workers conservative upper bound <= 3 GiB)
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

    # Aggregate 12 regimes & check hard invariants + 10 quantitative gates
    pooled = dict(
        brier_n=0.0, brier_d=0,
        find_n=0, find_d=0,
        neg_n=0, neg_d=0,
        fa_n=0, fa_d=0,
        un_n=0, un_d=0,
    )
    max_adj = {k: 0.0 for k in MAX_ADJ_GATES}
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
            "unsupported_release": _ratio(c["un_n"], c["un_d"]),
        }
        div = REDUCED_IDENTIFIABILITY_DIVISOR if res["adjusted"] else 1.0
        adj_metrics = {k: v / div for k, v in raw_metrics.items()}
        for k, v in adj_metrics.items():
            if v > max_adj[k]:
                max_adj[k] = v

        regime_summary[rname] = {
            "adjusted": res["adjusted"],
            "charts": CHARTS_PER_REGIME,
            "invariant_ok": inv_ok,
            "elapsed_sec": round(res["elapsed_sec"], 3),
            "raw": {k: round(v, 6) for k, v in raw_metrics.items()},
            "adj": {k: round(v, 6) for k, v in adj_metrics.items()},
        }
        detail = (
            f"adj_brier={adj_metrics['link_brier']:.4f}, adj_find={adj_metrics['finding_miss']:.4f}, "
            f"adj_neg={adj_metrics['negative_miss']:.4f}, adj_fa={adj_metrics['false_attribution']:.4f}, "
            f"adj_un={adj_metrics['unsupported_release']:.4f}"
            if inv_ok
            else f"Invariant failure: {res['first_error']}"
        )
        # Per-regime check: hard invariants + all 5 max-adjusted-regime gates on this regime
        reg_pass = inv_ok and all(adj_metrics[k] <= MAX_ADJ_GATES[k] for k in MAX_ADJ_GATES)
        record(
            "clinical_12_regimes",
            f"regime_{rname}",
            reg_pass,
            detail,
            {"adjusted": res["adjusted"], "raw": raw_metrics, "adj": adj_metrics},
        )

    pooled_metrics = {
        "link_brier": _ratio(pooled["brier_n"], pooled["brier_d"]),
        "finding_miss": _ratio(pooled["find_n"], pooled["find_d"]),
        "negative_miss": _ratio(pooled["neg_n"], pooled["neg_d"]),
        "false_attribution": _ratio(pooled["fa_n"], pooled["fa_d"]),
        "unsupported_release": _ratio(pooled["un_n"], pooled["un_d"]),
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

    for metric, limit in MAX_ADJ_GATES.items():
        val = max_adj[metric]
        passed = all_regimes_inv_ok and (val <= limit)
        headroom_pct = (1.0 - val / limit) * 100.0
        record(
            "max_adjusted_regime_gates",
            f"max_adj_{metric}",
            passed,
            f"value={val:.6f} <= {limit:.6f} (headroom {headroom_pct:+.1f}%)",
            {"value": val, "limit": limit, "headroom_pct": round(headroom_pct, 2)},
        )

    extra_summary = {
        "total_charts_evaluated": len(REGIME_SPECS) * CHARTS_PER_REGIME,
        "pooled": pooled_metrics,
        "max_adjusted_regime": max_adj,
        "pooled_gates": POOLED_GATES,
        "max_adj_gates": MAX_ADJ_GATES,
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
        print("Max adjusted regime losses:")
        for k, lim in MAX_ADJ_GATES.items():
            v = s["max_adjusted_regime"][k]
            print(f"  {k:<22}: {v:.5f} / {lim:.5f} ({(1 - v / lim) * 100:+.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
