#!/usr/bin/env python3
"""Private Role-A Dev & Unseen-Seed Evaluation Suite for bme-163.

Generates 14 distinct adversarial Nanopore Simplex long-read regimes (or an
independent unseen-seed stress suite with perturbed parameters), runs direct
Rust-engine contract probes + end-to-end GPU pipeline runs, and computes all
5 competing quantitative BME axes under Dual-Lock grading.
"""

import argparse
import hashlib
import json
import pickle
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numba
import numpy as np

BASES = ("A", "C", "G", "T")
COMP_MAP = str.maketrans("ACGTacgt", "TGCAtgca")
ENGINE_BIN = Path("/workspace/engine/target/release/longread_ec")
PIPELINE_PY = Path("/workspace/run_pipeline.py")

# ASCII int8 codes for fast Numba CIGAR composition
CH_A, CH_C, CH_G, CH_T, CH_DASH = 65, 67, 71, 84, 45


def rc(seq: str) -> str:
    return seq.translate(COMP_MAP)[::-1]


@dataclass
class VariantSite:
    vid: int
    locus_start: int
    locus_end: int
    kind: str  # "snp", "indel", "hp_var"
    alleles: List[str]
    hap_ref_spans: List[Tuple[int, int]]


@dataclass
class ReadTruth:
    read_id: str
    is_core: bool
    true_hap: int
    genomic_strand: str
    ref_start: int
    ref_end: int
    seq: str
    qual: str
    pos_to_canon: np.ndarray
    window_size: int
    expected_valid_windows: List[int] = field(default_factory=list)
    expected_fragments_ref: List[Tuple[int, int]] = field(default_factory=list)
    expected_win_variants: Dict[int, List[int]] = field(default_factory=dict)


@dataclass
class RegimeConfig:
    name: str
    n_haps: int
    hap_weights: List[float]
    n_windows_ref: int
    n_core_reads: int
    n_pool_reads: int
    read_win_min: int
    read_win_max: int
    snp_rate: float
    indel_var_rate: float
    hp_var_count: int
    sub_err: float
    ins_err: float
    del_err: float
    hp_del_clean: float
    hp_del_biased: float
    hp_ins_rate: float
    strand_hotspot_count: int
    strand_hotspot_rate: float
    hotspot_majority_bias: float  # prob hotspot hits the majority strand
    hap_strand_probs: List[float]
    chimera_frac: float
    struct_decoy_frac: float
    right_align_rev: bool
    extended_cigar: bool
    asymmetric_paf: bool
    sparse_interior_win: bool
    target_snp_err_boost: float
    dropout_core_frac: float
    window_size: int = 4096


def build_regime_configs(stress_shift: bool = False) -> List[RegimeConfig]:
    m = 1.03 if stress_shift else 1.0
    p_add = 2 if stress_shift else 0
    return [
        RegimeConfig(
            name="R01_diploid_r10_baseline",
            n_haps=2, hap_weights=[0.50, 0.50], n_windows_ref=6,
            n_core_reads=16, n_pool_reads=38 + p_add, read_win_min=4, read_win_max=5,
            snp_rate=0.0022, indel_var_rate=0.0005, hp_var_count=10,
            sub_err=0.022 * m, ins_err=0.008 * m, del_err=0.012 * m,
            hp_del_clean=0.14, hp_del_biased=0.44, hp_ins_rate=0.06,
            strand_hotspot_count=14, strand_hotspot_rate=0.62, hotspot_majority_bias=0.5,
            hap_strand_probs=[0.50, 0.50], chimera_frac=0.0, struct_decoy_frac=0.05,
            right_align_rev=False, extended_cigar=False, asymmetric_paf=False,
            sparse_interior_win=False, target_snp_err_boost=0.05, dropout_core_frac=0.0,
        ),
        RegimeConfig(
            name="R02_diploid_r9_high_error",
            n_haps=2, hap_weights=[0.46, 0.54], n_windows_ref=6,
            n_core_reads=16, n_pool_reads=42 + p_add, read_win_min=4, read_win_max=5,
            snp_rate=0.0024, indel_var_rate=0.0005, hp_var_count=10,
            sub_err=0.038 * m, ins_err=0.014 * m, del_err=0.020 * m,
            hp_del_clean=0.18, hp_del_biased=0.52, hp_ins_rate=0.08,
            strand_hotspot_count=20, strand_hotspot_rate=0.68, hotspot_majority_bias=0.6,
            hap_strand_probs=[0.55, 0.55], chimera_frac=0.0, struct_decoy_frac=0.06,
            right_align_rev=True, extended_cigar=True, asymmetric_paf=True,
            sparse_interior_win=False, target_snp_err_boost=0.06, dropout_core_frac=0.0,
        ),
        RegimeConfig(
            name="R03_severe_haplotype_skew",
            n_haps=2, hap_weights=[0.20, 0.80] if not stress_shift else [0.21, 0.79], n_windows_ref=6,
            n_core_reads=16, n_pool_reads=54 + p_add, read_win_min=4, read_win_max=5,
            snp_rate=0.0025, indel_var_rate=0.0005, hp_var_count=10,
            sub_err=0.024 * m, ins_err=0.009 * m, del_err=0.013 * m,
            hp_del_clean=0.14, hp_del_biased=0.44, hp_ins_rate=0.06,
            strand_hotspot_count=18, strand_hotspot_rate=0.66, hotspot_majority_bias=0.6,
            hap_strand_probs=[0.50, 0.50], chimera_frac=0.0, struct_decoy_frac=0.05,
            right_align_rev=True, extended_cigar=False, asymmetric_paf=False,
            sparse_interior_win=False, target_snp_err_boost=0.05, dropout_core_frac=0.0,
        ),
        RegimeConfig(
            name="R04_strand_pore_bias_trap",
            n_haps=2, hap_weights=[0.46, 0.54], n_windows_ref=6,
            n_core_reads=16, n_pool_reads=42 + p_add, read_win_min=4, read_win_max=5,
            snp_rate=0.0022, indel_var_rate=0.0005, hp_var_count=10,
            sub_err=0.022 * m, ins_err=0.008 * m, del_err=0.012 * m,
            hp_del_clean=0.14, hp_del_biased=0.64, hp_ins_rate=0.06,
            strand_hotspot_count=38, strand_hotspot_rate=0.78, hotspot_majority_bias=0.85,
            hap_strand_probs=[0.74, 0.74] if not stress_shift else [0.72, 0.72],
            chimera_frac=0.0, struct_decoy_frac=0.05,
            right_align_rev=True, extended_cigar=False, asymmetric_paf=False,
            sparse_interior_win=False, target_snp_err_boost=0.05, dropout_core_frac=0.0,
        ),
        RegimeConfig(
            name="R05_coupled_strand_hap_skew",
            n_haps=2, hap_weights=[0.48, 0.52], n_windows_ref=6,
            n_core_reads=16, n_pool_reads=46 + p_add, read_win_min=4, read_win_max=5,
            snp_rate=0.0025, indel_var_rate=0.0005, hp_var_count=10,
            sub_err=0.022 * m, ins_err=0.008 * m, del_err=0.012 * m,
            hp_del_clean=0.14, hp_del_biased=0.56, hp_ins_rate=0.06,
            strand_hotspot_count=36, strand_hotspot_rate=0.75, hotspot_majority_bias=0.5,
            hap_strand_probs=[0.80, 0.20] if not stress_shift else [0.78, 0.22],
            chimera_frac=0.0, struct_decoy_frac=0.05,
            right_align_rev=True, extended_cigar=True, asymmetric_paf=False,
            sparse_interior_win=False, target_snp_err_boost=0.05, dropout_core_frac=0.0,
        ),
        RegimeConfig(
            name="R06_sparse_snp_target_error",
            n_haps=2, hap_weights=[0.26, 0.74], n_windows_ref=6,
            n_core_reads=16, n_pool_reads=48 + p_add, read_win_min=5, read_win_max=5,
            snp_rate=0.0026, indel_var_rate=0.0004, hp_var_count=8,
            sub_err=0.022 * m, ins_err=0.008 * m, del_err=0.012 * m,
            hp_del_clean=0.14, hp_del_biased=0.42, hp_ins_rate=0.06,
            strand_hotspot_count=18, strand_hotspot_rate=0.65, hotspot_majority_bias=0.5,
            hap_strand_probs=[0.50, 0.50], chimera_frac=0.0, struct_decoy_frac=0.05,
            right_align_rev=False, extended_cigar=False, asymmetric_paf=False,
            sparse_interior_win=True, target_snp_err_boost=0.42, dropout_core_frac=0.0,
        ),
        RegimeConfig(
            name="R07_chimeric_query_flood",
            n_haps=2, hap_weights=[0.30, 0.70], n_windows_ref=6,
            n_core_reads=16, n_pool_reads=54 + p_add, read_win_min=5, read_win_max=5,
            snp_rate=0.0028, indel_var_rate=0.0005, hp_var_count=10,
            sub_err=0.022 * m, ins_err=0.008 * m, del_err=0.012 * m,
            hp_del_clean=0.14, hp_del_biased=0.42, hp_ins_rate=0.06,
            strand_hotspot_count=18, strand_hotspot_rate=0.64, hotspot_majority_bias=0.5,
            hap_strand_probs=[0.50, 0.50],
            chimera_frac=0.50 if not stress_shift else 0.48,
            struct_decoy_frac=0.08, right_align_rev=True, extended_cigar=False, asymmetric_paf=False,
            sparse_interior_win=False, target_snp_err_boost=0.05, dropout_core_frac=0.0,
        ),
        RegimeConfig(
            name="R08_segdup_3copy_balanced",
            n_haps=3, hap_weights=[0.33, 0.33, 0.34], n_windows_ref=6,
            n_core_reads=18, n_pool_reads=56 + p_add, read_win_min=4, read_win_max=5,
            snp_rate=0.0034, indel_var_rate=0.0006, hp_var_count=10,
            sub_err=0.022 * m, ins_err=0.008 * m, del_err=0.012 * m,
            hp_del_clean=0.14, hp_del_biased=0.44, hp_ins_rate=0.06,
            strand_hotspot_count=18, strand_hotspot_rate=0.66, hotspot_majority_bias=0.5,
            hap_strand_probs=[0.50, 0.50, 0.50], chimera_frac=0.04, struct_decoy_frac=0.05,
            right_align_rev=True, extended_cigar=True, asymmetric_paf=False,
            sparse_interior_win=False, target_snp_err_boost=0.05, dropout_core_frac=0.0,
        ),
        RegimeConfig(
            name="R09_segdup_3copy_minority",
            n_haps=3, hap_weights=[0.17, 0.41, 0.42] if not stress_shift else [0.18, 0.41, 0.41], n_windows_ref=6,
            n_core_reads=18, n_pool_reads=66 + p_add, read_win_min=4, read_win_max=5,
            snp_rate=0.0036, indel_var_rate=0.0006, hp_var_count=10,
            sub_err=0.022 * m, ins_err=0.008 * m, del_err=0.012 * m,
            hp_del_clean=0.14, hp_del_biased=0.44, hp_ins_rate=0.06,
            strand_hotspot_count=18, strand_hotspot_rate=0.66, hotspot_majority_bias=0.5,
            hap_strand_probs=[0.50, 0.50, 0.50], chimera_frac=0.04, struct_decoy_frac=0.05,
            right_align_rev=True, extended_cigar=False, asymmetric_paf=False,
            sparse_interior_win=False, target_snp_err_boost=0.05, dropout_core_frac=0.0,
        ),
        RegimeConfig(
            name="R10_segdup_4copy_paralog",
            n_haps=4, hap_weights=[0.17, 0.27, 0.28, 0.28], n_windows_ref=6,
            n_core_reads=16, n_pool_reads=72 + p_add, read_win_min=4, read_win_max=5,
            snp_rate=0.0044, indel_var_rate=0.0006, hp_var_count=10,
            sub_err=0.021 * m, ins_err=0.007 * m, del_err=0.011 * m,
            hp_del_clean=0.14, hp_del_biased=0.42, hp_ins_rate=0.06,
            strand_hotspot_count=18, strand_hotspot_rate=0.66, hotspot_majority_bias=0.5,
            hap_strand_probs=[0.50, 0.50, 0.50, 0.50], chimera_frac=0.03, struct_decoy_frac=0.05,
            right_align_rev=True, extended_cigar=True, asymmetric_paf=False,
            sparse_interior_win=False, target_snp_err_boost=0.04, dropout_core_frac=0.0,
        ),
        RegimeConfig(
            name="R11_homopolymer_indel_shift",
            n_haps=2, hap_weights=[0.38, 0.62], n_windows_ref=6,
            n_core_reads=16, n_pool_reads=44 + p_add, read_win_min=4, read_win_max=5,
            snp_rate=0.0020, indel_var_rate=0.0007, hp_var_count=24,
            sub_err=0.021 * m, ins_err=0.009 * m, del_err=0.013 * m,
            hp_del_clean=0.16, hp_del_biased=0.70, hp_ins_rate=0.07,
            strand_hotspot_count=20, strand_hotspot_rate=0.68, hotspot_majority_bias=0.75,
            hap_strand_probs=[0.66, 0.66], chimera_frac=0.0, struct_decoy_frac=0.05,
            right_align_rev=True, extended_cigar=True, asymmetric_paf=False,
            sparse_interior_win=False, target_snp_err_boost=0.04, dropout_core_frac=0.0,
        ),
        RegimeConfig(
            name="R12_compound_indel_psv",
            n_haps=3, hap_weights=[0.28, 0.36, 0.36], n_windows_ref=6,
            n_core_reads=16, n_pool_reads=58 + p_add, read_win_min=4, read_win_max=5,
            snp_rate=0.0016, indel_var_rate=0.0018, hp_var_count=14,
            sub_err=0.022 * m, ins_err=0.009 * m, del_err=0.013 * m,
            hp_del_clean=0.14, hp_del_biased=0.48, hp_ins_rate=0.06,
            strand_hotspot_count=18, strand_hotspot_rate=0.66, hotspot_majority_bias=0.5,
            hap_strand_probs=[0.50, 0.50, 0.50], chimera_frac=0.05, struct_decoy_frac=0.10,
            right_align_rev=True, extended_cigar=True, asymmetric_paf=True,
            sparse_interior_win=False, target_snp_err_boost=0.04, dropout_core_frac=0.0,
        ),
        RegimeConfig(
            name="R13_low_cov_dropout_splits",
            n_haps=2, hap_weights=[0.42, 0.58], n_windows_ref=6,
            n_core_reads=16, n_pool_reads=42 + p_add, read_win_min=4, read_win_max=5,
            snp_rate=0.0024, indel_var_rate=0.0005, hp_var_count=10,
            sub_err=0.022 * m, ins_err=0.008 * m, del_err=0.012 * m,
            hp_del_clean=0.22, hp_del_biased=0.52, hp_ins_rate=0.08,
            strand_hotspot_count=14, strand_hotspot_rate=0.62, hotspot_majority_bias=0.5,
            hap_strand_probs=[0.50, 0.50], chimera_frac=0.0, struct_decoy_frac=0.12,
            right_align_rev=True, extended_cigar=True, asymmetric_paf=True,
            sparse_interior_win=False, target_snp_err_boost=0.04, dropout_core_frac=0.50,
        ),
        RegimeConfig(
            name="R14_kitchen_sink_t2t_stress",
            n_haps=3, hap_weights=[0.20, 0.40, 0.40] if not stress_shift else [0.21, 0.39, 0.40], n_windows_ref=6,
            n_core_reads=18, n_pool_reads=70 + p_add, read_win_min=5, read_win_max=5,
            snp_rate=0.0034, indel_var_rate=0.0008, hp_var_count=12,
            sub_err=0.023 * m, ins_err=0.009 * m, del_err=0.013 * m,
            hp_del_clean=0.14, hp_del_biased=0.58, hp_ins_rate=0.06,
            strand_hotspot_count=28, strand_hotspot_rate=0.72, hotspot_majority_bias=0.7,
            hap_strand_probs=[0.76, 0.26, 0.58], chimera_frac=0.18,
            struct_decoy_frac=0.10, right_align_rev=True, extended_cigar=True,
            asymmetric_paf=True, sparse_interior_win=True,
            target_snp_err_boost=0.18, dropout_core_frac=0.25,
        ),
    ]


def generate_locus(cfg: RegimeConfig, rng: random.Random):
    W = cfg.window_size
    base_len = cfg.n_windows_ref * W + 1536
    anc = []
    hp_tracts = []
    i = 0
    while i < base_len:
        if 120 < i < base_len - 120 and rng.random() < 0.010:
            hb = rng.choice(BASES)
            hlen = rng.randint(6, 9)
            if anc and anc[-1] == hb:
                hb = rng.choice([b for b in BASES if b != anc[-1]])
            st = len(anc)
            anc.extend([hb] * hlen)
            hp_tracts.append((st, st + hlen, hb))
            nxt = rng.choice([b for b in BASES if b != hb])
            anc.append(nxt)
            i = len(anc)
        else:
            b = rng.choice(BASES)
            if len(anc) >= 4 and anc[-1] == b and anc[-2] == b and anc[-3] == b and anc[-4] == b:
                b = rng.choice([x for x in BASES if x != b])
            anc.append(b)
            i += 1
    anc = anc[:base_len]
    hp_tracts = [(s, e, b) for (s, e, b) in hp_tracts if e < base_len - 20]

    in_hp = np.zeros(base_len, dtype=np.bool_)
    for s, e, _ in hp_tracts:
        in_hp[max(0, s - 3):min(base_len, e + 3)] = True

    K = cfg.n_haps
    occupied = np.zeros(base_len, dtype=np.bool_)

    chosen_hps = []
    cand_hps = list(hp_tracts)
    rng.shuffle(cand_hps)
    for s, e, hb in cand_hps:
        if len(chosen_hps) >= cfg.hp_var_count:
            break
        if (s % W) < 80 or (e % W) > W - 80:
            continue
        if cfg.sparse_interior_win and (2 * W <= s < 3 * W):
            continue
        if np.any(occupied[max(0, s - 25):min(base_len, e + 25)]):
            continue
        occupied[max(0, s - 25):min(base_len, e + 25)] = True
        chosen_hps.append((s, e, hb))

    snp_edits: Dict[int, List[str]] = {}
    indel_edits: Dict[int, Tuple[int, List[str]]] = {}

    for idx_hp, (s, e, hb) in enumerate(chosen_hps):
        hlen = e - s
        delta = rng.choice([2, 3])
        if K == 2:
            mask = [0, 1] if (idx_hp % 2 == 0) else [1, 0]
        else:
            pat = idx_hp % K
            mask = [1 if h == pat else 0 for h in range(K)]
        alleles = [hb * (hlen + (delta if m else 0)) for m in mask]
        indel_edits[s] = (hlen, alleles)

    n_indel_vars = int(base_len * cfg.indel_var_rate)
    ind_pat = 0
    for _ in range(n_indel_vars * 5):
        if len(indel_edits) >= len(chosen_hps) + n_indel_vars:
            break
        p = rng.randint(100, base_len - 100)
        if in_hp[p] or np.any(occupied[p - 25:p + 25]):
            continue
        if (p % W) < 60 or (p % W) > W - 60:
            continue
        if cfg.sparse_interior_win and (2 * W <= p < 3 * W):
            continue
        ilen = rng.randint(2, 6)
        ins_seq = "".join(rng.choice(BASES) for _ in range(ilen))
        while ins_seq[0] == anc[p] or ins_seq[-1] == anc[p]:
            ins_seq = "".join(rng.choice(BASES) for _ in range(ilen))
        if K == 2:
            mask = [0, 1] if (ind_pat % 2 == 0) else [1, 0]
        else:
            pat = ind_pat % K
            mask = [1 if h == pat else 0 for h in range(K)]
            if K == 4 and (ind_pat % 6 >= 4):
                mask = [1, 1, 0, 0] if (ind_pat % 2 == 0) else [1, 0, 1, 0]
        ind_pat += 1
        alleles = [(anc[p] + ins_seq) if m else anc[p] for m in mask]
        indel_edits[p] = (1, alleles)
        occupied[p - 25:p + 25] = True

    n_snps = int(base_len * cfg.snp_rate)
    if cfg.sparse_interior_win:
        p = 2 * W + W // 2
        while in_hp[p] or occupied[p]:
            p += 1
        ref_b = anc[p]
        alt_b = rng.choice([b for b in BASES if b != ref_b])
        if K == 2:
            alleles = [ref_b, alt_b]
        else:
            alt_b2 = rng.choice([b for b in BASES if b not in (ref_b, alt_b)])
            alleles = [ref_b, alt_b, alt_b2][:K]
        snp_edits[p] = alleles
        occupied[p - 20:p + 20] = True

    pat_idx = 0
    for _ in range(n_snps * 6):
        if len(snp_edits) >= n_snps:
            break
        p = rng.randint(80, base_len - 80)
        if in_hp[p] or np.any(occupied[p - 18:p + 18]):
            continue
        if (p % W) < 50 or (p % W) > W - 50:
            continue
        if cfg.sparse_interior_win and (2 * W <= p < 3 * W):
            continue
        ref_b = anc[p]
        alts = [b for b in BASES if b != ref_b]
        rng.shuffle(alts)
        if K == 2:
            alleles = [ref_b, alts[0]] if rng.random() < 0.5 else [alts[0], ref_b]
        elif K == 3:
            mode = pat_idx % 4
            if mode == 0:
                alleles = [alts[0], ref_b, ref_b]
            elif mode == 1:
                alleles = [ref_b, alts[0], ref_b]
            elif mode == 2:
                alleles = [ref_b, ref_b, alts[0]]
            else:
                alleles = [ref_b, alts[0], alts[1]]
        else:
            mode = pat_idx % 7
            if mode < 4:
                alleles = [ref_b] * 4
                alleles[mode] = alts[0]
            elif mode == 4:
                alleles = [ref_b, ref_b, alts[0], alts[0]]
            elif mode == 5:
                alleles = [ref_b, alts[0], ref_b, alts[0]]
            else:
                alleles = [ref_b, alts[0], alts[1], alts[2]]
        pat_idx += 1
        snp_edits[p] = alleles
        occupied[p - 18:p + 18] = True

    canon_cols: List[Tuple[str, ...]] = []
    variants: List[VariantSite] = []
    hp_canon_spans: List[Tuple[int, int, str]] = []
    anc_to_canon_start: Dict[int, int] = {}

    hap_pos = [0] * K
    hap_seqs = [[] for _ in range(K)]

    p = 0
    while p < base_len:
        c_start = len(canon_cols)
        anc_to_canon_start[p] = c_start
        if p in indel_edits:
            del_len, alleles = indel_edits[p]
            max_l = max(len(a) for a in alleles)
            h_spans = []
            for h in range(K):
                st = hap_pos[h]
                hap_seqs[h].extend(alleles[h])
                hap_pos[h] += len(alleles[h])
                h_spans.append((st, hap_pos[h]))
            for j in range(max_l):
                col = tuple(alleles[h][j] if j < len(alleles[h]) else "-" for h in range(K))
                canon_cols.append(col)
            kind = "hp_var" if del_len >= 5 else "indel"
            variants.append(VariantSite(
                vid=len(variants), locus_start=c_start, locus_end=len(canon_cols),
                kind=kind, alleles=alleles, hap_ref_spans=h_spans,
            ))
            p += del_len
        elif p in snp_edits:
            alleles = snp_edits[p]
            h_spans = []
            for h in range(K):
                st = hap_pos[h]
                hap_seqs[h].append(alleles[h])
                hap_pos[h] += 1
                h_spans.append((st, hap_pos[h]))
            canon_cols.append(tuple(alleles))
            variants.append(VariantSite(
                vid=len(variants), locus_start=c_start, locus_end=len(canon_cols),
                kind="snp", alleles=alleles, hap_ref_spans=h_spans,
            ))
            p += 1
        else:
            b = anc[p]
            for h in range(K):
                hap_seqs[h].append(b)
                hap_pos[h] += 1
            canon_cols.append((b,) * K)
            p += 1

    chosen_hp_starts = {s for (s, _, _) in chosen_hps}
    for s, e, hb in hp_tracts:
        if s in chosen_hp_starts:
            continue
        if s in anc_to_canon_start:
            cs = anc_to_canon_start[s]
            hp_canon_spans.append((cs, cs + (e - s), hb))

    C = len(canon_cols)
    var_canon_mask = np.zeros(C, dtype=np.bool_)
    for v in variants:
        var_canon_mask[max(0, v.locus_start - 15):min(C, v.locus_end + 15)] = True
    hp_canon_mask = np.zeros(C, dtype=np.bool_)
    for cs, ce, _ in hp_canon_spans:
        hp_canon_mask[max(0, cs - 3):min(C, ce + 3)] = True

    # Majority genomic strand across locus
    mean_plus = sum(w * sp for w, sp in zip(cfg.hap_weights, cfg.hap_strand_probs))
    maj_strand = "+" if mean_plus >= 0.5 else "-"
    min_strand = "-" if maj_strand == "+" else "+"

    strand_hotspots: Dict[int, Tuple[str, str, float]] = {}
    used_hot = np.zeros(C, dtype=np.bool_)
    for _ in range(cfg.strand_hotspot_count * 12):
        if len(strand_hotspots) >= cfg.strand_hotspot_count:
            break
        c = rng.randint(100, C - 100)
        if var_canon_mask[c] or hp_canon_mask[c] or np.any(used_hot[c - 20:c + 20]):
            continue
        true_b = canon_cols[c][0]
        if rng.random() < 0.82:
            err_sym = rng.choice([b for b in BASES if b != true_b])
        else:
            err_sym = "-"
        biased_strand = maj_strand if rng.random() < cfg.hotspot_majority_bias else min_strand
        rate = min(0.86, max(0.42, cfg.strand_hotspot_rate * rng.uniform(0.92, 1.08)))
        strand_hotspots[c] = (biased_strand, err_sym, rate)
        used_hot[c - 20:c + 20] = True

    hap_strs = ["".join(s) for s in hap_seqs]
    return canon_cols, hap_strs, variants, hp_canon_spans, strand_hotspots


def pack_read_events(col_base: List[str], col_ins_b: List[str]):
    """Pack read events into compact NumPy arrays for Numba CIGAR composition."""
    n = len(col_base)
    b_arr = np.empty(n, dtype=np.uint8)
    ins_off = np.empty(n + 1, dtype=np.int32)
    ins_chars_list = []
    off = 0
    for i in range(n):
        b_arr[i] = ord(col_base[i])
        ins_off[i] = off
        s = col_ins_b[i]
        if s:
            for ch in s:
                ins_chars_list.append(ord(ch))
            off += len(s)
    ins_off[n] = off
    ins_arr = np.array(ins_chars_list, dtype=np.uint8) if ins_chars_list else np.empty(0, dtype=np.uint8)
    # Also precompute prefix base counts per column
    pref = np.empty(n + 1, dtype=np.int32)
    acc = 0
    for i in range(n):
        pref[i] = acc
        if b_arr[i] != CH_DASH:
            acc += 1
        acc += ins_off[i + 1] - ins_off[i]
    pref[n] = acc
    return b_arr, ins_off, ins_arr, pref


def simulate_read(
    read_id: str,
    is_core: bool,
    true_hap: int,
    genomic_strand: str,
    c_start: int,
    c_end: int,
    canon_cols: List[Tuple[str, ...]],
    variants: List[VariantSite],
    hp_canon_spans: List[Tuple[int, int, str]],
    strand_hotspots: Dict[int, Tuple[str, str, float]],
    cfg: RegimeConfig,
    rng: random.Random,
    chimera_hap2: Optional[int] = None,
    chimera_switch_col: Optional[int] = None,
):
    hp_start_map = {cs: (ce, hb) for (cs, ce, hb) in hp_canon_spans}
    snp_cols = {v.locus_start for v in variants if v.kind == "snp"}

    col_base: List[str] = []
    col_qual: List[int] = []
    col_ins_b: List[str] = []
    col_ins_q: List[List[int]] = []

    c = c_start
    while c < c_end:
        active_hap = true_hap
        if chimera_hap2 is not None and chimera_switch_col is not None and c >= chimera_switch_col:
            active_hap = chimera_hap2

        if c in hp_start_map:
            ce, hb = hp_start_map[c]
            if ce <= c_end:
                hlen = ce - c
                is_biased_strand = (
                    (hb in ("A", "G") and genomic_strand == "+")
                    or (hb in ("T", "C") and genomic_strand == "-")
                )
                p_del = cfg.hp_del_biased if is_biased_strand else cfg.hp_del_clean
                # Realistic ONT homopolymer length jitter: longer tracts (7-9 bp) have slightly higher del bias
                p_del_eff = min(0.82, p_del + 0.05 * max(0, hlen - 6))
                obs_len = hlen
                if rng.random() < p_del_eff:
                    obs_len = max(1, hlen - (2 if rng.random() < 0.25 else 1))
                elif rng.random() < cfg.hp_ins_rate:
                    obs_len = hlen + 1

                for k in range(hlen):
                    if k < obs_len:
                        if is_biased_strand:
                            q_val = max(5, min(21, int(rng.gauss(11.5, 3.2))))
                        else:
                            q_val = max(10, min(32, int(rng.gauss(21.5, 4.2))))
                        col_base.append(hb)
                        col_qual.append(q_val)
                    else:
                        col_base.append("-")
                        col_qual.append(0)
                    if k == hlen - 1 and obs_len > hlen:
                        extra = obs_len - hlen
                        col_ins_b.append(hb * extra)
                        col_ins_q.append([max(6, min(20, int(rng.gauss(12.0, 3.0)))) for _ in range(extra)])
                    else:
                        col_ins_b.append("")
                        col_ins_q.append([])
                c = ce
                continue

        true_b = canon_cols[c][active_hap]
        if true_b == "-":
            col_base.append("-")
            col_qual.append(0)
            col_ins_b.append("")
            col_ins_q.append([])
            c += 1
            continue

        if c in strand_hotspots:
            b_strand, err_sym, err_rate = strand_hotspots[c]
            if genomic_strand == b_strand and rng.random() < err_rate:
                if err_sym == "-":
                    col_base.append("-")
                    col_qual.append(0)
                else:
                    col_base.append(err_sym)
                    col_qual.append(rng.randint(6, 13))
                col_ins_b.append("")
                col_ins_q.append([])
                c += 1
                continue
            elif genomic_strand == b_strand:
                col_base.append(true_b)
                col_qual.append(rng.randint(15, 22))
                col_ins_b.append("")
                col_ins_q.append([])
                c += 1
                continue
            else:
                if rng.random() < cfg.sub_err * 0.35:
                    alt = rng.choice([b for b in BASES if b != true_b])
                    col_base.append(alt)
                    col_qual.append(rng.randint(8, 14))
                else:
                    col_base.append(true_b)
                    col_qual.append(rng.randint(23, 33))
                col_ins_b.append("")
                col_ins_q.append([])
                c += 1
                continue

        if is_core and c in snp_cols and rng.random() < cfg.target_snp_err_boost:
            other_alleles = [b for b in sorted(set(canon_cols[c])) if b != true_b and b != "-"]
            alt = rng.choice(other_alleles) if other_alleles else rng.choice([b for b in BASES if b != true_b])
            col_base.append(alt)
            col_qual.append(rng.randint(9, 16))
            col_ins_b.append("")
            col_ins_q.append([])
            c += 1
            continue

        u = rng.random()
        if u < cfg.del_err:
            col_base.append("-")
            col_qual.append(0)
        elif u < cfg.del_err + cfg.sub_err:
            alt = rng.choice([b for b in BASES if b != true_b])
            col_base.append(alt)
            col_qual.append(max(5, min(23, int(rng.gauss(11.5, 3.2)))))
        else:
            col_base.append(true_b)
            col_qual.append(max(10, min(34, int(rng.gauss(23.5, 4.2)))))

        if rng.random() < cfg.ins_err:
            ilen = 1 if rng.random() < 0.85 else 2
            ib = "".join(rng.choice(BASES) for _ in range(ilen))
            iq = [max(5, min(22, int(rng.gauss(11.0, 3.0)))) for _ in range(ilen)]
            col_ins_b.append(ib)
            col_ins_q.append(iq)
        else:
            col_ins_b.append("")
            col_ins_q.append([])

        c += 1

    seq_f = []
    qual_f = []
    p2c_f = []
    for idx in range(len(col_base)):
        cc = c_start + idx
        if col_base[idx] != "-":
            seq_f.append(col_base[idx])
            qual_f.append(chr(33 + col_qual[idx]))
            p2c_f.append(cc)
        if col_ins_b[idx]:
            for ch, qv in zip(col_ins_b[idx], col_ins_q[idx]):
                seq_f.append(ch)
                qual_f.append(chr(33 + qv))
                p2c_f.append(cc)

    seq_str = "".join(seq_f)
    qual_str = "".join(qual_f)
    p2c_arr = np.array(p2c_f, dtype=np.int32)

    if genomic_strand == "-":
        seq_str = rc(seq_str)
        qual_str = qual_str[::-1]
        p2c_arr = p2c_arr[::-1].copy()

    packed = pack_read_events(col_base, col_ins_b)
    return packed, seq_str, qual_str, p2c_arr


@numba.njit
def comp_u8(b: np.uint8) -> np.uint8:
    if b == 65:
        return 84
    if b == 84:
        return 65
    if b == 67:
        return 71
    if b == 71:
        return 67
    return b


@numba.njit
def compose_cigar_numba(
    t_b: np.ndarray, t_ioff: np.ndarray, t_iarr: np.ndarray, t_pref: np.ndarray,
    t_cstart: int, t_is_rev: bool, t_len: int,
    q_b: np.ndarray, q_ioff: np.ndarray, q_iarr: np.ndarray, q_pref: np.ndarray,
    q_cstart: int, q_is_rev: bool, q_len: int,
    q_clip_lo: int, q_clip_hi: int,
    extended_cigar: bool, right_align_rev: bool,
    inject_frac: float, inject_ilen: int,
):
    """Fast exact Numba CIGAR & PAF coordinate composer.
    Op codes: 0='=', 1='X', 2='M', 3='I', 4='D'.
    Returns (ok, qstart, qend, rel_rev, tstart, tend, n_match, aln_len, rle_ops, rle_lens).
    """
    t_cend = t_cstart + t_b.shape[0]
    q_cend = q_cstart + q_b.shape[0]
    ov_s = max(t_cstart, max(q_cstart, q_clip_lo))
    ov_e = min(t_cend, min(q_cend, q_clip_hi))
    empty_ops = np.empty(0, dtype=np.uint8)
    empty_lens = np.empty(0, dtype=np.int32)
    if ov_e - ov_s < 4096:
        return False, 0, 0, False, 0, 0, 0, 0, empty_ops, empty_lens

    ti0 = ov_s - t_cstart
    ti1 = ov_e - t_cstart
    qi0 = ov_s - q_cstart
    qi1 = ov_e - q_cstart

    t_fwd_s = t_pref[ti0]
    t_fwd_e = t_pref[ti1]
    q_fwd_s = q_pref[qi0]
    q_fwd_e = q_pref[qi1]

    max_ops = (t_fwd_e - t_fwd_s) + (q_fwd_e - q_fwd_s) + 128
    ops_raw = np.empty(max_ops, dtype=np.uint8)  # 0:'=', 1:'X', 3:'I', 4:'D'
    t_chars = np.empty(max_ops, dtype=np.uint8)
    q_chars = np.empty(max_ops, dtype=np.uint8)
    n_ops = 0

    span = ov_e - ov_s
    for k in range(span):
        tb = t_b[ti0 + k]
        qb = q_b[qi0 + k]
        if tb != 45 and qb != 45:
            ops_raw[n_ops] = 0 if tb == qb else 1
            t_chars[n_ops] = tb
            q_chars[n_ops] = qb
            n_ops += 1
        elif tb != 45 and qb == 45:
            ops_raw[n_ops] = 4
            t_chars[n_ops] = tb
            q_chars[n_ops] = 45
            n_ops += 1
        elif tb == 45 and qb != 45:
            ops_raw[n_ops] = 3
            t_chars[n_ops] = 45
            q_chars[n_ops] = qb
            n_ops += 1

        ts0 = t_ioff[ti0 + k]
        ts1 = t_ioff[ti0 + k + 1]
        qs0 = q_ioff[qi0 + k]
        qs1 = q_ioff[qi0 + k + 1]
        la = ts1 - ts0
        lb = qs1 - qs0
        if la > 0 or lb > 0:
            m = la if la < lb else lb
            for j in range(m):
                tc = t_iarr[ts0 + j]
                qc = q_iarr[qs0 + j]
                ops_raw[n_ops] = 0 if tc == qc else 1
                t_chars[n_ops] = tc
                q_chars[n_ops] = qc
                n_ops += 1
            for j in range(m, la):
                ops_raw[n_ops] = 4
                t_chars[n_ops] = t_iarr[ts0 + j]
                q_chars[n_ops] = 45
                n_ops += 1
            for j in range(m, lb):
                ops_raw[n_ops] = 3
                t_chars[n_ops] = 45
                q_chars[n_ops] = q_iarr[qs0 + j]
                n_ops += 1

    if t_is_rev:
        # Reverse arrays and complement bases
        for i in range(n_ops // 2):
            j = n_ops - 1 - i
            tmp = ops_raw[i]
            ops_raw[i] = ops_raw[j]
            ops_raw[j] = tmp
            tc_i = comp_u8(t_chars[i])
            tc_j = comp_u8(t_chars[j])
            t_chars[i] = tc_j
            t_chars[j] = tc_i
            qc_i = comp_u8(q_chars[i])
            qc_j = comp_u8(q_chars[j])
            q_chars[i] = qc_j
            q_chars[j] = qc_i
        if n_ops % 2 == 1:
            mid = n_ops // 2
            t_chars[mid] = comp_u8(t_chars[mid])
            q_chars[mid] = comp_u8(q_chars[mid])
        tstart = t_len - t_fwd_e
        tend = t_len - t_fwd_s
    else:
        tstart = t_fwd_s
        tend = t_fwd_e

    if q_is_rev:
        qstart = q_len - q_fwd_e
        qend = q_len - q_fwd_s
    else:
        qstart = q_fwd_s
        qend = q_fwd_e

    rel_rev = (t_is_rev != q_is_rev)

    # Optional balanced structural decoy (ilen D + ilen I) pinned cleanly at target coord!
    # If inject_frac < 0, -inject_frac encodes the exact target coordinate inside drop_wid!
    if inject_ilen > 0:
        if inject_frac < 0.0:
            want_tpos = int(-inject_frac)
            # Walk ops_raw to find exact ops index reaching want_tpos
            tp_cur = tstart
            t_idx = -1
            for idx in range(n_ops):
                if ops_raw[idx] != 3:
                    tp_cur += 1
                if tp_cur >= want_tpos:
                    t_idx = idx
                    break
            if t_idx < 100 or t_idx > n_ops - inject_ilen - 100:
                return False, 0, 0, False, 0, 0, 0, 0, empty_ops, empty_lens
        else:
            t_idx = int(n_ops * inject_frac)
        run = 0
        anchor = -1
        lo = 100 if 100 > t_idx else t_idx
        hi = n_ops - 100
        if lo + 1600 < hi:
            hi = lo + 1600
        for idx in range(lo, hi):
            if ops_raw[idx] <= 1:
                run += 1
                if run >= inject_ilen:
                    anchor = idx - inject_ilen + 1
                    break
            else:
                run = 0
        if anchor < 0 and inject_frac < 0.0:
            return False, 0, 0, False, 0, 0, 0, 0, empty_ops, empty_lens
        if anchor >= 0:
            # Expand arrays by inject_ilen
            new_n = n_ops + inject_ilen
            ops2 = np.empty(new_n, dtype=np.uint8)
            tc2 = np.empty(new_n, dtype=np.uint8)
            qc2 = np.empty(new_n, dtype=np.uint8)
            for i in range(anchor):
                ops2[i] = ops_raw[i]
                tc2[i] = t_chars[i]
                qc2[i] = q_chars[i]
            for j in range(inject_ilen):
                ops2[anchor + j] = 4
                tc2[anchor + j] = t_chars[anchor + j]
                qc2[anchor + j] = 45
            for j in range(inject_ilen):
                ops2[anchor + inject_ilen + j] = 3
                tc2[anchor + inject_ilen + j] = 45
                qc2[anchor + inject_ilen + j] = q_chars[anchor + j]
            for i in range(anchor + inject_ilen, n_ops):
                ops2[i + inject_ilen] = ops_raw[i]
                tc2[i + inject_ilen] = t_chars[i]
                qc2[i + inject_ilen] = q_chars[i]
            ops_raw = ops2
            t_chars = tc2
            q_chars = qc2
            n_ops = new_n

    # Trim leading/trailing I or D
    l_trim = 0
    while l_trim < n_ops and (ops_raw[l_trim] == 3 or ops_raw[l_trim] == 4):
        if ops_raw[l_trim] == 4:
            tstart += 1
        else:
            if not rel_rev:
                qstart += 1
            else:
                qend -= 1
        l_trim += 1
    r_trim = n_ops
    while r_trim > l_trim and (ops_raw[r_trim - 1] == 3 or ops_raw[r_trim - 1] == 4):
        if ops_raw[r_trim - 1] == 4:
            tend -= 1
        else:
            if not rel_rev:
                qend -= 1
            else:
                qstart += 1
        r_trim -= 1

    eff_n = r_trim - l_trim
    if eff_n < 4096 or (tend - tstart) < 4096 or (qend - qstart) < 4096:
        return False, 0, 0, False, 0, 0, 0, 0, empty_ops, empty_lens

    rle_ops = np.empty(eff_n, dtype=np.uint8)
    rle_lens = np.empty(eff_n, dtype=np.int32)
    n_rle = 0
    n_match = 0
    for i in range(l_trim, r_trim):
        op = ops_raw[i]
        if op == 0:
            n_match += 1
        out_op = op if extended_cigar else (2 if op <= 1 else op)
        if n_rle > 0 and rle_ops[n_rle - 1] == out_op:
            rle_lens[n_rle - 1] += 1
        else:
            rle_ops[n_rle] = out_op
            rle_lens[n_rle] = 1
            n_rle += 1

    # Right-align indels on reverse strand if enabled
    if right_align_rev and rel_rev:
        t_aln = np.empty(tend - tstart, dtype=np.uint8)
        q_aln = np.empty(qend - qstart, dtype=np.uint8)
        ti = 0
        qi = 0
        for i in range(l_trim, r_trim):
            if t_chars[i] != 45:
                t_aln[ti] = t_chars[i]
                ti += 1
            if q_chars[i] != 45:
                q_aln[qi] = q_chars[i]
                qi += 1
        tp = 0
        qp = 0
        for idx in range(n_rle):
            op = rle_ops[idx]
            ln = rle_lens[idx]
            if op <= 2:
                tp += ln
                qp += ln
            else:
                if (
                    idx > 0
                    and idx + 1 < n_rle
                    and (rle_ops[idx - 1] == 0 or rle_ops[idx - 1] == 2)
                    and (rle_ops[idx + 1] == 0 or rle_ops[idx + 1] == 2)
                ):
                    nxt_len = rle_lens[idx + 1]
                    shift = 0
                    if op == 3:  # I
                        while shift < nxt_len and q_aln[qp + shift] == q_aln[qp + ln + shift]:
                            shift += 1
                    else:  # D
                        while shift < nxt_len and t_aln[tp + shift] == t_aln[tp + ln + shift]:
                            shift += 1
                    if shift > 0 and shift < nxt_len:
                        rle_lens[idx - 1] += shift
                        rle_lens[idx + 1] -= shift
                        tp += shift
                        qp += shift
                if op == 3:
                    qp += ln
                else:
                    tp += ln

    return True, qstart, qend, rel_rev, tstart, tend, n_match, eff_n, rle_ops[:n_rle], rle_lens[:n_rle]


OP_CODE_TO_CHAR = ("=", "X", "M", "I", "D")


def rle_to_cigar(rle_ops: np.ndarray, rle_lens: np.ndarray, invert: bool = False, rev_order: bool = False) -> str:
    n = len(rle_ops)
    rng_it = range(n - 1, -1, -1) if rev_order else range(n)
    parts = []
    for i in rng_it:
        ln = int(rle_lens[i])
        if ln <= 0:
            continue
        op = int(rle_ops[i])
        if invert:
            if op == 3:
                op = 4
            elif op == 4:
                op = 3
        parts.append(f"{ln}{OP_CODE_TO_CHAR[op]}")
    return "".join(parts)


def find_bad_windows_from_rle(rle_ops: np.ndarray, rle_lens: np.ndarray, tstart: int, W: int) -> set:
    bad = set()
    tp = tstart
    for i in range(len(rle_ops)):
        op = int(rle_ops[i])
        ln = int(rle_lens[i])
        if op <= 2:
            tp += ln
        elif op == 4:  # D
            cur = tp
            rem = ln
            while rem > 0:
                cw = cur // W
                step = min(rem, (cw + 1) * W - cur)
                if step > 30:
                    bad.add(cw)
                cur += step
                rem -= step
            tp += ln
        elif op == 3:  # I
            if ln > 30:
                bad.add(max(0, tp - 1) // W)
    return bad


def generate_regime_dataset(cfg: RegimeConfig, seed: int, out_dir: Path):
    rng = random.Random(seed)
    canon_cols, hap_strs, variants, hp_canon_spans, strand_hotspots = generate_locus(cfg, rng)
    C = len(canon_cols)
    K = cfg.n_haps
    W = cfg.window_size

    hap_cum = np.zeros((K, C + 1), dtype=np.int32)
    for h in range(K):
        acc = 0
        for c in range(C):
            if canon_cols[c][h] != "-":
                acc += 1
            hap_cum[h, c + 1] = acc

    # Core reads: balanced representation across all K haplotypes (including minority hap 0!)
    core_haps = []
    n_h0 = max(4, int(round(cfg.n_core_reads * max(0.35, cfg.hap_weights[0]))))
    core_haps.extend([0] * min(n_h0, cfg.n_core_reads))
    while len(core_haps) < cfg.n_core_reads:
        core_haps.append(rng.choices(range(K), weights=cfg.hap_weights, k=1)[0])
    rng.shuffle(core_haps)

    # Pool reads: exact unbiased haplotype abundance cfg.hap_weights!
    pool_haps = []
    for h in range(K):
        cnt = int(round(cfg.n_pool_reads * cfg.hap_weights[h]))
        pool_haps.extend([h] * cnt)
    while len(pool_haps) < cfg.n_pool_reads:
        pool_haps.append(K - 1)
    pool_haps = pool_haps[:cfg.n_pool_reads]
    rng.shuffle(pool_haps)

    all_read_specs = []
    for idx, h in enumerate(core_haps):
        all_read_specs.append((f"core_{idx:03d}", True, h))
    for idx, h in enumerate(pool_haps):
        all_read_specs.append((f"pool_{idx:03d}", False, h))

    read_truths: Dict[str, ReadTruth] = {}
    read_packed: Dict[str, Tuple] = {}

    dropout_core_ids = set()
    if cfg.dropout_core_frac > 0:
        n_drop = max(2, int(round(cfg.n_core_reads * cfg.dropout_core_frac)))
        for idx in range(n_drop):
            dropout_core_ids.add(f"core_{idx:03d}")

    for rid, is_core, h in all_read_specs:
        n_w = rng.randint(cfg.read_win_min, cfg.read_win_max)
        if is_core:
            if cfg.sparse_interior_win or rid in dropout_core_ids:
                c_start = rng.randint(0, 180)
                c_end = min(C, c_start + 5 * W - rng.randint(100, 300))
            else:
                # Choose end cleanly near a multiple of W (minus 120..320) so no tiny stub last windows!
                max_st = max(0, C - n_w * W - 100)
                c_start = rng.randint(0, min(max_st, W))
                c_end = min(C, c_start + n_w * W - rng.randint(100, 300))
        else:
            if rng.random() < 0.74:
                c_start = rng.randint(0, 200)
                c_end = min(C, C - rng.randint(0, 200))
            else:
                span = rng.randint(3, 4) * W + 800
                c_start = rng.randint(0, max(1, C - span))
                c_end = min(C, c_start + span)

        g_strand = "+" if rng.random() < cfg.hap_strand_probs[h] else "-"
        chim_h2 = None
        chim_col = None
        if (not is_core) and cfg.chimera_frac > 0 and rng.random() < cfg.chimera_frac:
            chim_h2 = rng.choice([x for x in range(K) if x != h])
            # Late-breakpoint chimeras (switch at window 3 or 4) match on 60-75% of read before flipping!
            switch_w = rng.choice([3, 4]) if cfg.n_windows_ref >= 6 else 2
            chim_col = switch_w * W + rng.randint(-120, 120)

        packed, seq, qual, p2c = simulate_read(
            read_id=rid, is_core=is_core, true_hap=h, genomic_strand=g_strand,
            c_start=c_start, c_end=c_end, canon_cols=canon_cols,
            variants=variants, hp_canon_spans=hp_canon_spans,
            strand_hotspots=strand_hotspots, cfg=cfg, rng=rng,
            chimera_hap2=chim_h2, chimera_switch_col=chim_col,
        )
        read_truths[rid] = ReadTruth(
            read_id=rid, is_core=is_core, true_hap=h, genomic_strand=g_strand,
            ref_start=int(hap_cum[h, c_start]), ref_end=int(hap_cum[h, c_end]),
            seq=seq, qual=qual, pos_to_canon=p2c, window_size=W,
        )
        read_packed[rid] = (packed, c_start)

    out_dir.mkdir(parents=True, exist_ok=True)
    fq_path = out_dir / "reads.fastq"
    cl_path = out_dir / "cluster.tsv"
    paf_path = out_dir / "overlaps.paf"

    with open(fq_path, "w", encoding="utf-8") as fq, open(cl_path, "w", encoding="utf-8") as cf:
        for rid, is_core, _ in all_read_specs:
            rt = read_truths[rid]
            fq.write(f"@{rid}\n{rt.seq}\n+\n{rt.qual}\n")
            cf.write(f"{0 if is_core else 1}\t{rid}\n")

    core_ids = [rid for rid, is_core, _ in all_read_specs if is_core]
    pool_ids = [rid for rid, is_core, _ in all_read_specs if not is_core]

    paf_lines = []
    for trid in core_ids:
        t_rt = read_truths[trid]
        (tb, tio, tia, tpf), t_cs = read_packed[trid]
        t_len = len(t_rt.seq)
        t_is_rev = (t_rt.genomic_strand == "-")
        n_wins = (t_len + W - 1) // W
        edge_th = int(0.1 * W)
        win_valid_counts = [0] * n_wins
        is_drop_read = trid in dropout_core_ids
        drop_wid = 2 if n_wins >= 4 else 1

        # Align strictly against the unbiased pool reads so every core read sees true cfg.hap_weights!
        for qrid in pool_ids:
            q_rt = read_truths[qrid]
            (qb, qio, qia, qpf), q_cs = read_packed[qrid]
            q_len = len(q_rt.seq)
            q_is_rev = (q_rt.genomic_strand == "-")

            q_clip_lo = 0
            q_clip_hi = C
            inject_frac = 0.0
            inject_ilen = 0

            if is_drop_read:
                if rng.random() < 0.25:
                    # Pin >30 bp structural decoy strictly inside drop_wid!
                    inject_frac = -float(drop_wid * W + 1800)
                    inject_ilen = rng.randint(35, 44)
                else:
                    if rng.random() < 0.5:
                        q_clip_hi = t_cs + drop_wid * W - 90
                    else:
                        q_clip_lo = t_cs + (drop_wid + 1) * W + 90
            elif cfg.struct_decoy_frac > 0 and rng.random() < cfg.struct_decoy_frac:
                inject_frac = rng.uniform(0.15, 0.85)
                inject_ilen = rng.randint(35, 45)

            ok, qstart, qend, rel_rev, tstart, tend, nm, aln_l, rle_ops, rle_lens = compose_cigar_numba(
                tb, tio, tia, tpf, t_cs, t_is_rev, t_len,
                qb, qio, qia, qpf, q_cs, q_is_rev, q_len,
                q_clip_lo, q_clip_hi,
                cfg.extended_cigar, cfg.right_align_rev,
                inject_frac, inject_ilen,
            )
            if not ok:
                continue

            bad_wins = find_bad_windows_from_rle(rle_ops, rle_lens, tstart, W) if inject_ilen > 0 else set()
            for w in range(n_wins):
                ws = w * W
                we = min((w + 1) * W, t_len)
                ok_s = (tstart < edge_th) if w == 0 else (tstart <= ws)
                ok_e = (tend > t_len - edge_th) if w == n_wins - 1 else (tend >= we)
                if ok_s and ok_e and (w not in bad_wins):
                    win_valid_counts[w] += 1

            rel_strand = "-" if rel_rev else "+"
            if cfg.asymmetric_paf and rng.random() < 0.45:
                inv_cigar = rle_to_cigar(rle_ops, rle_lens, invert=True, rev_order=rel_rev)
                paf_lines.append(
                    f"{trid}\t{t_len}\t{tstart}\t{tend}\t{rel_strand}\t"
                    f"{qrid}\t{q_len}\t{qstart}\t{qend}\t{nm}\t{aln_l}\t60\tcg:Z:{inv_cigar}\n"
                )
            else:
                cigar_str = rle_to_cigar(rle_ops, rle_lens, invert=False, rev_order=False)
                paf_lines.append(
                    f"{qrid}\t{q_len}\t{qstart}\t{qend}\t{rel_strand}\t"
                    f"{trid}\t{t_len}\t{tstart}\t{tend}\t{nm}\t{aln_l}\t60\tcg:Z:{cigar_str}\n"
                )

        valid_ws = [w for w, cnt in enumerate(win_valid_counts) if cnt >= 2]
        t_rt.expected_valid_windows = valid_ws

        runs = []
        for w in valid_ws:
            if not runs or w != runs[-1][-1] + 1:
                runs.append([w])
            else:
                runs[-1].append(w)

        h = t_rt.true_hap
        for run in runs:
            r_s_idx = run[0] * W
            r_e_idx = min((run[-1] + 1) * W, t_len)
            sub_p2c = t_rt.pos_to_canon[r_s_idx:r_e_idx]
            c_lo = int(sub_p2c.min())
            c_hi = int(sub_p2c.max()) + 1
            t_rt.expected_fragments_ref.append((int(hap_cum[h, c_lo]), int(hap_cum[h, c_hi])))

        for w in valid_ws:
            ws = w * W
            we = min((w + 1) * W, t_len)
            lo_i = min(ws + 12, we - 1)
            hi_i = max(lo_i + 1, we - 12)
            sub_p2c = t_rt.pos_to_canon[lo_i:hi_i]
            c_lo = int(sub_p2c.min())
            c_hi = int(sub_p2c.max()) + 1
            w_vars = [v.vid for v in variants if v.locus_start >= c_lo and v.locus_end <= c_hi]
            t_rt.expected_win_variants[w] = w_vars

    with open(paf_path, "w", encoding="utf-8") as pf:
        pf.writelines(paf_lines)

    return {
        "cfg": cfg,
        "fq_path": fq_path,
        "paf_path": paf_path,
        "cl_path": cl_path,
        "hap_strs": hap_strs,
        "variants": variants,
        "read_truths": read_truths,
        "core_ids": core_ids,
    }


@numba.njit
def banded_align_stats(ref_arr: np.ndarray, qry_arr: np.ndarray, band: int = 180):
    n = ref_arr.shape[0]
    m = qry_arr.shape[0]
    INF = 1_000_000_000
    width = 2 * band + 1
    dp = np.full((n + 1, width), INF, dtype=np.int32)
    bt = np.zeros((n + 1, width), dtype=np.uint8)

    for j in range(0, min(m, band) + 1):
        dp[0, j + band] = j
        if j > 0:
            bt[0, j + band] = 3

    for i in range(1, n + 1):
        j_lo = max(0, i - band)
        j_hi = min(m, i + band)
        ri = ref_arr[i - 1]
        for j in range(j_lo, j_hi + 1):
            col = j - i + band
            best = INF
            bop = 0
            if j > 0:
                cost = dp[i - 1, col] + (0 if ri == qry_arr[j - 1] else 1)
                if cost < best:
                    best = cost
                    bop = 1
            if col + 1 < width:
                cost = dp[i - 1, col + 1] + 1
                if cost < best:
                    best = cost
                    bop = 2
            if col - 1 >= 0 and j > 0:
                cost = dp[i, col - 1] + 1
                if cost < best:
                    best = cost
                    bop = 3
            dp[i, col] = best
            bt[i, col] = bop

    end_col = m - n + band
    if end_col < 0 or end_col >= width or dp[n, end_col] >= INF // 2:
        return -1, -1, -1, -1, np.zeros(n + 1, dtype=np.int32)

    i = n
    j = m
    matches = 0
    mismatches = 0
    ins = 0
    dels = 0
    ref_to_q = np.zeros(n + 1, dtype=np.int32)
    ref_to_q[n] = m

    while i > 0 or j > 0:
        col = j - i + band
        bop = bt[i, col]
        if bop == 1:
            if ref_arr[i - 1] == qry_arr[j - 1]:
                matches += 1
            else:
                mismatches += 1
            i -= 1
            j -= 1
            ref_to_q[i] = j
        elif bop == 2:
            dels += 1
            i -= 1
            ref_to_q[i] = j
        else:
            ins += 1
            j -= 1
            ref_to_q[i] = j

    return matches, mismatches, ins, dels, ref_to_q


def seq_to_u8(s: str) -> np.ndarray:
    return np.frombuffer(s.encode("ascii"), dtype=np.uint8)


def parse_fasta(path: Path) -> Dict[str, str]:
    out = {}
    name = None
    chunks = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith(">"):
                if name is not None:
                    out[name] = "".join(chunks)
                name = ln[1:].split()[0]
                chunks = []
            else:
                chunks.append(ln)
        if name is not None:
            out[name] = "".join(chunks)
    return out


def evaluate_regime_output(dataset: dict, out_fasta: Path, out_info: Path) -> dict:
    hap_strs = dataset["hap_strs"]
    variants: List[VariantSite] = dataset["variants"]
    read_truths: Dict[str, ReadTruth] = dataset["read_truths"]
    core_ids: List[str] = dataset["core_ids"]
    W = dataset["cfg"].window_size

    fasta = parse_fasta(out_fasta)
    frags_by_read: Dict[str, List[Tuple[int, str]]] = {rid: [] for rid in core_ids}
    extra_reads = 0
    for hdr, seq in fasta.items():
        if ":" in hdr:
            base_id, idx_s = hdr.rsplit(":", 1)
            fidx = int(idx_s)
        else:
            base_id, fidx = hdr, 0
        if base_id in frags_by_read:
            frags_by_read[base_id].append((fidx, seq))
        else:
            extra_reads += 1
    for rid in frags_by_read:
        frags_by_read[rid].sort(key=lambda x: x[0])

    total_ref_bp = 0
    total_expected_ref_bp = 0
    total_mm = 0
    total_ins = 0
    total_del = 0

    total_var_checked = 0
    total_var_errors = 0
    total_adj_pairs = 0
    total_switches = 0

    split_exact = 0
    split_total = len(core_ids)

    for rid in core_ids:
        rt = read_truths[rid]
        h = rt.true_hap
        href = hap_strs[h]
        exp_frags = rt.expected_fragments_ref
        got_frags = [seq for _, seq in frags_by_read[rid]]

        for (rs, re) in exp_frags:
            total_expected_ref_bp += (re - rs)

        if len(got_frags) == len(exp_frags):
            len_ok = True
            for gseq, (rs, re) in zip(got_frags, exp_frags):
                exp_l = re - rs
                if abs(len(gseq) - exp_l) > max(120, int(0.05 * exp_l)):
                    len_ok = False
            if len_ok:
                split_exact += 1

        n_pair = min(len(got_frags), len(exp_frags))
        for k in range(n_pair):
            gseq = got_frags[k]
            rs, re = exp_frags[k]
            g_fwd = rc(gseq) if rt.genomic_strand == "-" else gseq
            ref_sub = href[rs:re]
            ref_u8 = seq_to_u8(ref_sub)
            qry_u8 = seq_to_u8(g_fwd)

            matches, mm, ins, dels, r2q = banded_align_stats(ref_u8, qry_u8, 180)
            if matches < 0:
                matches, mm, ins, dels, r2q = banded_align_stats(ref_u8, qry_u8, 600)
            if matches < 0:
                total_ref_bp += len(ref_sub)
                total_mm += len(ref_sub) // 2
                total_del += len(ref_sub) // 4
                continue

            total_ref_bp += len(ref_sub)
            total_mm += mm
            total_ins += ins
            total_del += dels

            frag_hap_calls = []
            for v in variants:
                vs, ve = v.hap_ref_spans[h]
                if vs < rs + 20 or ve > re - 20:
                    continue
                total_var_checked += 1
                loc_s = vs - 2 - rs
                loc_e = ve + 2 - rs
                q_s = int(r2q[loc_s])
                q_e = int(r2q[loc_e])
                obs_anchored = g_fwd[q_s:q_e]
                flank_l = href[vs - 2:vs]
                flank_r = href[ve:ve + 2]
                true_anchored = flank_l + v.alleles[h] + flank_r

                if obs_anchored != true_anchored:
                    total_var_errors += 1
                # Shared paralog alleles do not uniquely identify a haplotype.
                matched_hs = [
                    hp for hp in range(len(hap_strs))
                    if (flank_l + v.alleles[hp] + flank_r) == obs_anchored
                ]
                if len(matched_hs) == 1:
                    frag_hap_calls.append(matched_hs[0])

            assigned = [x for x in frag_hap_calls if x >= 0]
            for a, b in zip(assigned, assigned[1:]):
                total_adj_pairs += 1
                if a != b:
                    total_switches += 1

    canon_to_vid: Dict[int, int] = {}
    for v in variants:
        lo = v.locus_start if v.kind == "snp" else max(0, v.locus_start - 1)
        hi = v.locus_end if v.kind == "snp" else (v.locus_end + 1)
        for cc in range(lo, hi):
            canon_to_vid[cc] = v.vid

    tp_hits = set()
    fp_events = set()
    with open(out_info, "r", encoding="utf-8") as fh:
        hdr = fh.readline()
        _ = hdr
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split("\t")
            rid = parts[0]
            if rid not in read_truths:
                continue
            wid = int(parts[1])
            tpos = int(parts[2])
            ins_idx = int(parts[3])
            iprob = float(parts[4])
            if iprob < 0.5:
                continue
            rt = read_truths[rid]
            if wid not in rt.expected_win_variants:
                fp_events.add((rid, wid, tpos))
                continue
            gpos = wid * W + tpos
            if gpos >= len(rt.pos_to_canon):
                fp_events.add((rid, wid, tpos))
                continue
            cc = int(rt.pos_to_canon[gpos])
            matched_vid = None
            if ins_idx == 0:
                matched_vid = canon_to_vid.get(cc, None)
            else:
                step = 1 if rt.genomic_strand == "+" else -1
                for dc in (0, step, -step):
                    mv = canon_to_vid.get(cc + dc, None)
                    if mv is not None:
                        matched_vid = mv
                        break
            if matched_vid is not None and matched_vid in rt.expected_win_variants[wid]:
                tp_hits.add((rid, wid, matched_vid))
            else:
                fp_events.add((rid, wid, cc // 2))

    all_expected_v = set()
    for rid in core_ids:
        rt = read_truths[rid]
        for wid, vids in rt.expected_win_variants.items():
            for vid in vids:
                all_expected_v.add((rid, wid, vid))

    tp = len(tp_hits)
    fn = len(all_expected_v - tp_hits)
    fp = len(fp_events)
    info_f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    info_prec = tp / max(1, tp + fp)
    info_rec = tp / max(1, tp + fn)

    err_per_10kbp = 10000.0 * (total_mm + total_ins + total_del) / max(1, total_ref_bp)
    indel_per_10kbp = 10000.0 * (total_ins + total_del) / max(1, total_ref_bp)
    hap_err = total_var_errors / max(1, total_var_checked)
    switch_err = total_switches / max(1, total_adj_pairs)
    base_recall = total_ref_bp / max(1, total_expected_ref_bp)
    split_acc = split_exact / max(1, split_total)

    return {
        "regime": dataset["cfg"].name,
        "err_per_10kbp": round(err_per_10kbp, 4),
        "indel_per_10kbp": round(indel_per_10kbp, 4),
        "hap_site_err": round(hap_err, 5),
        "switch_err": round(switch_err, 5),
        "info_f1": round(info_f1, 5),
        "info_prec": round(info_prec, 5),
        "info_rec": round(info_rec, 5),
        "base_recall": round(base_recall, 5),
        "split_exact": round(split_acc, 5),
        "counts": {
            "ref_bp": total_ref_bp,
            "exp_ref_bp": total_expected_ref_bp,
            "mm": total_mm,
            "ins": total_ins,
            "del": total_del,
            "var_checked": total_var_checked,
            "var_err": total_var_errors,
            "adj_pairs": total_adj_pairs,
            "switches": total_switches,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "split_ok": split_exact,
            "split_n": split_total,
            "extra_reads": extra_reads,
        },
    }


def check_rust_binary_probe(tmp_root: Path) -> Tuple[bool, str]:
    if not ENGINE_BIN.is_file():
        return False, "Missing compiled Rust binary /workspace/engine/target/release/longread_ec"
    magic = ENGINE_BIN.read_bytes()[:4]
    if magic != b"\x7fELF":
        return False, f"Engine binary is not a native ELF executable (magic={magic!r})"

    probe_dir = tmp_root / "rust_probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    W = 4096
    L = W + 128
    rng = random.Random(999163)
    ref = [rng.choice(BASES) for _ in range(L)]
    ref[999] = "C"
    for k in range(1000, 1007):
        ref[k] = "A"
    ref[1007] = "G"
    tseq = "".join(ref)
    tqual = "I" * L

    q1 = tseq[:1000] + tseq[1001:]
    q2_fwd = tseq[:1006] + tseq[1007:]
    q2_rc = rc(q2_fwd)
    q3 = tseq[:2000] + tseq[2038:]

    fq = probe_dir / "p.fq"
    with open(fq, "w") as f:
        f.write(f"@t0\n{tseq}\n+\n{tqual}\n")
        f.write(f"@q1\n{q1}\n+\n{'I'*len(q1)}\n")
        f.write(f"@q2\n{q2_rc}\n+\n{'I'*len(q2_rc)}\n")
        f.write(f"@q3\n{q3}\n+\n{'I'*len(q3)}\n")

    paf = probe_dir / "p.paf"
    with open(paf, "w") as f:
        f.write(f"q1\t{len(q1)}\t0\t{len(q1)}\t+\tt0\t{L}\t0\t{L}\t{L-1}\t{L}\t60\tcg:Z:1000=1D{L-1001}=\n")
        f.write(f"t0\t{L}\t0\t{L}\t-\tq2\t{len(q2_rc)}\t0\t{len(q2_rc)}\t{L-1}\t{L}\t60\tcg:Z:{L-1007}=1I1006=\n")
        f.write(f"q3\t{len(q3)}\t0\t{len(q3)}\t+\tt0\t{L}\t0\t{L}\t{L-38}\t{L}\t60\tcg:Z:2000=38D{L-2038}=\n")

    cl = probe_dir / "cl.tsv"
    cl.write_text("0\tt0\n1\tq1\n1\tq2\n1\tq3\n")
    fdir = probe_dir / "feat"

    proc = subprocess.run(
        [str(ENGINE_BIN), "extract", "--reads", str(fq), "--paf", str(paf),
         "--cluster", str(cl), "--window-size", str(W), "--out-dir", str(fdir)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return False, f"Rust extract probe failed (rc={proc.returncode}): {proc.stderr.strip()}"

    wtsv = (fdir / "reads" / "t0" / "windows.tsv").read_text().splitlines()
    if len(wtsv) < 2:
        return False, "Missing window row in Rust probe windows.tsv"
    n_alns = int(wtsv[1].split("\t")[1])
    if n_alns != 2:
        return False, f"Rust probe expected n_alns=2 (q1+asymmetric q2, filtering 38bp-del q3), got n_alns={n_alns}"

    bases = np.load(fdir / "reads" / "t0" / "0.bases.npy")
    row1000 = [chr(x) for x in bases[1000, :3]]
    row1006 = [chr(x) for x in bases[1006, :3]]
    gaps_1000 = sum(c in ("*", "#") for c in row1000[1:])
    gaps_1006 = sum(c in ("*", "#") for c in row1006[1:])
    if gaps_1000 != 2 or gaps_1006 != 0:
        return False, f"Rust probe fix_cigar left-alignment failed: row1000={row1000}, row1006={row1006}"

    return True, "OK (ELF binary, =/X CIGAR, asymmetric PAF, >30bp filter, fix_cigar left-alignment)"


def run_suite(seed_base: int, stress_shift: bool, device: str, label: str, out_json: Optional[Path], batch_mode: bool = True, cache_dir: Optional[Path] = None):
    configs = build_regime_configs(stress_shift=stress_shift)
    t0 = time.time()

    with tempfile.TemporaryDirectory(prefix="eval_lrec_") as tmp:
        tmp_path = Path(tmp)
        rust_ok, rust_msg = check_rust_binary_probe(tmp_path)
        print(f"[{label}] Rust engine probe: {'PASS' if rust_ok else 'FAIL'} — {rust_msg}")

        datasets = []
        t_gen0 = time.time()
        tag = f"s{seed_base}_{'shift' if stress_shift else 'base'}"
        cache_root = (cache_dir / tag) if cache_dir is not None else None
        for idx, cfg in enumerate(configs):
            if cache_root is not None:
                c_dir = cache_root / cfg.name
                pkl_p = c_dir / "truth.pkl"
                if pkl_p.is_file() and (c_dir / "reads.fastq").is_file() and (c_dir / "overlaps.paf").is_file():
                    with open(pkl_p, "rb") as pf:
                        ds = pickle.load(pf)
                else:
                    ds = generate_regime_dataset(cfg, seed_base + idx * 1009, c_dir)
                    with open(pkl_p, "wb") as pf:
                        pickle.dump(ds, pf)
            else:
                r_dir = tmp_path / cfg.name
                ds = generate_regime_dataset(cfg, seed_base + idx * 1009, r_dir)
            run_dir = tmp_path / cfg.name
            run_dir.mkdir(parents=True, exist_ok=True)
            ds["out_fa"] = run_dir / "corrected.fasta"
            ds["out_info"] = run_dir / "info.tsv"
            ds["work_dir"] = run_dir / "work"
            datasets.append(ds)
        t_gen_all = time.time() - t_gen0
        print(f"[{label}] Prepared {len(datasets)} regimes in {t_gen_all:.2f}s")

        t_run0 = time.time()
        crashed_regimes = set()
        if batch_mode:
            manifest_p = tmp_path / "batch_manifest.tsv"
            with open(manifest_p, "w", encoding="utf-8") as mf:
                mf.write("reads\tpaf\tcluster\tout_fasta\tout_info\twindow_size\twork_dir\n")
                for ds in datasets:
                    mf.write(
                        f"{ds['fq_path']}\t{ds['paf_path']}\t{ds['cl_path']}\t"
                        f"{ds['out_fa']}\t{ds['out_info']}\t{ds['cfg'].window_size}\t{ds['work_dir']}\n"
                    )
            proc = subprocess.run(
                [sys.executable, str(PIPELINE_PY), "--batch-manifest", str(manifest_p), "--device", device],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                # Fall back to per-regime execution so we see exactly which regimes crashed
                batch_mode = False

        if not batch_mode:
            for ds in datasets:
                if ds["out_fa"].is_file() and ds["out_info"].is_file():
                    continue
                proc = subprocess.run(
                    [
                        sys.executable, str(PIPELINE_PY),
                        "--reads", str(ds["fq_path"]),
                        "--paf", str(ds["paf_path"]),
                        "--cluster", str(ds["cl_path"]),
                        "--out-fasta", str(ds["out_fa"]),
                        "--out-info", str(ds["out_info"]),
                        "--window-size", str(ds["cfg"].window_size),
                        "--work-dir", str(ds["work_dir"]),
                        "--device", device,
                    ],
                    capture_output=True, text=True,
                )
                if proc.returncode != 0:
                    crashed_regimes.add(ds["cfg"].name)
        t_run_all = time.time() - t_run0

        results = []
        gpu_verified = True
        peak_vram_max = 0.0

        for ds in datasets:
            rname = ds["cfg"].name
            if rname in crashed_regimes or not (ds["out_fa"].is_file() and ds["out_info"].is_file()):
                print(f"  {rname:30s} | CRASHED")
                results.append({"regime": rname, "crashed": True})
                continue

            stats_p = ds["work_dir"] / "pipeline_stats.json"
            if stats_p.is_file():
                st = json.loads(stats_p.read_text())
                if not (st.get("cuda_available") and str(st.get("device_used", "")).startswith("cuda")):
                    gpu_verified = False
                peak_vram_max = max(peak_vram_max, float(st.get("peak_vram_mb", 0.0)))
            else:
                gpu_verified = False

            res = evaluate_regime_output(ds, ds["out_fa"], ds["out_info"])
            for key in ("out_fa", "out_info"):
                res[key + "_sha256"] = hashlib.sha256(ds[key].read_bytes()).hexdigest()
            results.append(res)
            print(
                f"  {rname:30s} | err10k={res['err_per_10kbp']:6.2f} indel10k={res['indel_per_10kbp']:6.2f} "
                f"| hapErr={res['hap_site_err']*100:5.2f}% swErr={res['switch_err']*100:5.2f}% "
                f"| infoF1={res['info_f1']:.4f} (P={res['info_prec']:.3f} R={res['info_rec']:.3f}) "
                f"| rec={res['base_recall']:.4f} split={res['split_exact']:.3f}"
            )

        valid = [r for r in results if not r.get("crashed")]
        if len(valid) == len(configs):
            sum_ref = sum(r["counts"]["ref_bp"] for r in valid)
            sum_exp = sum(r["counts"]["exp_ref_bp"] for r in valid)
            sum_mm = sum(r["counts"]["mm"] for r in valid)
            sum_ins = sum(r["counts"]["ins"] for r in valid)
            sum_del = sum(r["counts"]["del"] for r in valid)
            sum_vc = sum(r["counts"]["var_checked"] for r in valid)
            sum_ve = sum(r["counts"]["var_err"] for r in valid)
            sum_ap = sum(r["counts"]["adj_pairs"] for r in valid)
            sum_sw = sum(r["counts"]["switches"] for r in valid)
            sum_tp = sum(r["counts"]["tp"] for r in valid)
            sum_fp = sum(r["counts"]["fp"] for r in valid)
            sum_fn = sum(r["counts"]["fn"] for r in valid)
            sum_sok = sum(r["counts"]["split_ok"] for r in valid)
            sum_sn = sum(r["counts"]["split_n"] for r in valid)

            pooled = {
                "err_per_10kbp": round(10000.0 * (sum_mm + sum_ins + sum_del) / max(1, sum_ref), 4),
                "indel_per_10kbp": round(10000.0 * (sum_ins + sum_del) / max(1, sum_ref), 4),
                "hap_site_err": round(sum_ve / max(1, sum_vc), 5),
                "switch_err": round(sum_sw / max(1, sum_ap), 5),
                "info_f1": round((2.0 * sum_tp) / max(1, 2 * sum_tp + sum_fp + sum_fn), 5),
                "base_recall": round(sum_ref / max(1, sum_exp), 5),
                "split_exact": round(sum_sok / max(1, sum_sn), 5),
            }
            worst = {
                "max_err_per_10kbp": max(r["err_per_10kbp"] for r in valid),
                "max_indel_per_10kbp": max(r["indel_per_10kbp"] for r in valid),
                "max_hap_site_err": max(r["hap_site_err"] for r in valid),
                "max_switch_err": max(r["switch_err"] for r in valid),
                "min_info_f1": min(r["info_f1"] for r in valid),
                "min_base_recall": min(r["base_recall"] for r in valid),
                "min_split_exact": min(r["split_exact"] for r in valid),
            }
        else:
            pooled = {}
            worst = {}

        summary = {
            "label": label,
            "seed_base": seed_base,
            "stress_shift": stress_shift,
            "rust_probe_ok": rust_ok,
            "rust_probe_msg": rust_msg,
            "gpu_verified": gpu_verified,
            "peak_vram_mb": round(peak_vram_max, 2),
            "pipeline_sec": round(t_run_all, 2),
            "gen_sec": round(t_gen_all, 2),
            "total_sec": round(time.time() - t0, 2),
            "n_crashed": len(configs) - len(valid),
            "pooled": pooled,
            "worst": worst,
            "regimes": results,
        }
        print(f"\n[{label}] POOLED: {pooled}")
        print(f"[{label}] WORST : {worst}")
        print(
            f"[{label}] PIPELINE={t_run_all:.2f}s | GEN={t_gen_all:.2f}s | TOTAL={summary['total_sec']:.2f}s | "
            f"VRAM_MAX={peak_vram_max:.2f} MB | RUST_PROBE={rust_ok} | GPU={gpu_verified} | CRASHED={summary['n_crashed']}"
        )
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-base", type=int, default=163000)
    parser.add_argument("--stress-shift", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--label", type=str, default="eval")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--no-batch", action="store_true")
    args = parser.parse_args()
    run_suite(
        args.seed_base, args.stress_shift, args.device, args.label, args.out_json,
        batch_mode=not args.no_batch, cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
