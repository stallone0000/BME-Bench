#!/usr/bin/env python3
"""Independent deterministic genomic & Nanopore Simplex-like long-read simulator
and reference Section 3 window-validity oracle, built strictly from CONTRACT.md.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math
import numpy as np

BASES = ("A", "C", "G", "T")
COMP_TRANS = str.maketrans("ACGTacgt", "TGCAtgca")


def rc(seq: str) -> str:
    return seq.translate(COMP_TRANS)[::-1]


@dataclass
class VariantSite:
    vid: int
    kind: str  # "snp", "indel", "hp_var"
    locus_start: int
    locus_end: int
    hap_spans: List[Tuple[int, int]]  # (hs, he) per haplotype
    alleles: List[str]
    flank_l: str
    flank_r: str


@dataclass
class CoreReadTruth:
    read_id: str
    hap: int
    genomic_strand: str  # '+' or '-'
    read_len: int
    read_pos_to_msa: List[int]  # len == read_len
    read_pos_to_hap: List[int]  # len == read_len (closest hap pos on true hap)
    valid_windows: List[int]  # 0-based wids with n_alns >= 2 under Contract S3
    n_windows: int
    expected_runs: List[Tuple[int, int, int, int]]  # (w_start, w_end_incl, hap_rs, hap_re)


@dataclass
class RegimeTruth:
    name: str
    k_haps: int
    window_size: int
    hap_seqs: List[str]
    variants: List[VariantSite]
    core_reads: Dict[str, CoreReadTruth]


@dataclass
class RegimeSpec:
    name: str
    seed: int
    k_haps: int
    hap_weights: List[float]
    n_core: int = 16
    n_neighbor: int = 44
    locus_len: int = 25600
    window_size: int = 4096
    n_snps: int = 48
    n_short_indels: int = 6
    n_hp_vars: int = 4
    n_homopolymers: int = 32
    hp_bias_del: float = 0.76
    hp_clean_del: float = 0.16
    n_hotspots: int = 18
    hotspot_bias_rate: float = 0.78
    hotspot_clean_rate: float = 0.01
    global_fwd_prob: float = 0.50
    hap_fwd_probs: Optional[List[float]] = None  # Coupled haplotype-strand skew
    chimeric_frac: float = 0.0
    chimeric_late_only: bool = False
    sparse_interior: bool = False
    target_snp_err: float = 0.0
    extended_cigar: bool = False
    asymmetric_paf: bool = False
    rev_right_align: bool = False
    sv_decoy_frac: float = 0.0
    n_dropout_reads: int = 0
    sv_induced_dropout: bool = False
    p_sub: float = 0.0065
    p_del: float = 0.0060
    p_ins: float = 0.0055


def _gen_backbone(rng: np.random.Generator, length: int) -> List[str]:
    """Generate DNA sequence with ~48% GC and no accidental >=5bp homopolymers."""
    probs = np.array([0.26, 0.24, 0.24, 0.26])
    seq: List[str] = []
    run_base = ""
    run_len = 0
    idx_choices = rng.choice(4, size=length * 2, p=probs)
    ptr = 0
    while len(seq) < length:
        if ptr >= len(idx_choices):
            idx_choices = rng.choice(4, size=length, p=probs)
            ptr = 0
        b = BASES[int(idx_choices[ptr])]
        ptr += 1
        if b == run_base:
            if run_len >= 4:
                continue
            run_len += 1
        else:
            run_base = b
            run_len = 1
        seq.append(b)
    return seq


def _build_locus(spec: RegimeSpec, rng: np.random.Generator):
    """Build K haplotype sequences aligned on a shared MSA coordinate grid."""
    K = spec.k_haps
    L = spec.locus_len
    backbone = _gen_backbone(rng, L)

    # Choose variant positions along backbone
    # Keep >= 400 bp from edges so variants sit comfortably inside reads
    min_spacing = 75
    var_positions: List[Tuple[int, str]] = []  # (backbone_pos, kind)
    occupied = np.zeros(L, dtype=bool)

    def reserve(pos: int, pad_l: int, pad_r: int) -> bool:
        lo = max(0, pos - pad_l)
        hi = min(L, pos + pad_r)
        if np.any(occupied[lo:hi]):
            return False
        occupied[lo:hi] = True
        return True

    if K >= 2:
        if spec.sparse_interior:
            # Dense SNPs in flanking regions [500..7800] and [17600..L-500],
            # sparse interior [8400..17000] with only 1-2 SNPs per 4096 bp window!
            flank_zones = [(500, 7800), (17600, L - 500)]
            for zs, ze in flank_zones:
                cand = np.linspace(zs, ze, spec.n_snps // 2, dtype=int)
                for c in cand:
                    p = int(c + rng.integers(-60, 61))
                    p = max(zs, min(ze - 1, p))
                    if reserve(p, min_spacing, min_spacing):
                        var_positions.append((p, "snp"))
            # Sparse interior: place 1 SNP around 10200, 1 around 14300, 1 around 16100
            for p in (9800, 12400, 14900, 16500):
                if p < L - 600 and reserve(p, min_spacing, min_spacing):
                    var_positions.append((p, "snp"))
        else:
            # Distribute SNPs across the locus
            target_n = spec.n_snps
            for _ in range(target_n * 20):
                if len(var_positions) >= target_n:
                    break
                p = int(rng.integers(500, L - 500))
                if reserve(p, min_spacing, min_spacing):
                    var_positions.append((p, "snp"))

        # Short indels
        n_ind = 0
        for _ in range(spec.n_short_indels * 30):
            if n_ind >= spec.n_short_indels:
                break
            p = int(rng.integers(600, L - 600))
            if spec.sparse_interior and 8000 <= p <= 17400:
                continue
            if reserve(p, min_spacing, min_spacing):
                var_positions.append((p, "indel"))
                n_ind += 1

        # Homopolymer length variants
        n_hpv = 0
        for _ in range(spec.n_hp_vars * 30):
            if n_hpv >= spec.n_hp_vars:
                break
            p = int(rng.integers(600, L - 600))
            if spec.sparse_interior and 8000 <= p <= 17400:
                continue
            if reserve(p, min_spacing, min_spacing):
                var_positions.append((p, "hp_var"))
                n_hpv += 1

    var_positions.sort(key=lambda x: x[0])

    # Plant non-variant homopolymers (6-9 bp) on backbone
    hp_backbone: Dict[int, Tuple[str, int, str]] = {}  # pos -> (base, len, biased_strand)
    n_hp_placed = 0
    for _ in range(spec.n_homopolymers * 30):
        if n_hp_placed >= spec.n_homopolymers:
            break
        p = int(rng.integers(300, L - 300))
        if reserve(p, 28, 28):
            hb = BASES[int(rng.integers(0, 4))]
            hlen = int(rng.integers(6, 10))
            # If global strand is skewed toward '+', bias 75% of homopolymers on '+'
            if spec.global_fwd_prob > 0.6:
                bstrand = "+" if rng.random() < 0.78 else "-"
            elif spec.global_fwd_prob < 0.4:
                bstrand = "-" if rng.random() < 0.78 else "+"
            else:
                bstrand = "+" if rng.random() < 0.5 else "-"
            hp_backbone[p] = (hb, hlen, bstrand)
            n_hp_placed += 1

    # Plant strand-biased hotspots on backbone
    hotspots_bb: Dict[int, Tuple[str, str]] = {}  # pos -> (err_allele, biased_strand)
    n_hs_placed = 0
    for _ in range(spec.n_hotspots * 40):
        if n_hs_placed >= spec.n_hotspots:
            break
        p = int(rng.integers(400, L - 400))
        if reserve(p, 28, 28):
            ref_b = backbone[p]
            if rng.random() < 0.72:
                alts = [b for b in BASES if b != ref_b]
                err_a = alts[int(rng.integers(0, 3))]
            else:
                err_a = "*"  # systematic deletion hotspot
            if spec.global_fwd_prob > 0.6:
                bstrand = "+" if rng.random() < 0.80 else "-"
            elif spec.global_fwd_prob < 0.4:
                bstrand = "-" if rng.random() < 0.80 else "+"
            else:
                bstrand = "+" if rng.random() < 0.5 else "-"
            hotspots_bb[p] = (err_a, bstrand)
            n_hs_placed += 1

    # Construct MSA columns cleanly from backbone + variants + homopolymers
    var_map = {p: kind for p, kind in var_positions}
    msa_cols: List[List[str]] = [[] for _ in range(K)]
    # Metadata attached to MSA coordinates
    hp_tracts_msa: List[Tuple[int, int, str, str]] = []  # (msa_s, msa_e, base, biased_strand)
    hotspots_msa: Dict[int, Tuple[str, str]] = {}  # msa_col -> (err_allele, biased_strand)
    var_msa_meta: List[Tuple[int, str, int, int]] = []  # (vid, kind, msa_s, msa_e)

    vid_counter = 0
    snp_rot = 0

    for p in range(L):
        if p in var_map:
            kind = var_map[p]
            ms = len(msa_cols[0])
            if kind == "snp":
                ref_b = backbone[p]
                alts = [b for b in BASES if b != ref_b]
                rng.shuffle(alts)
                if K == 2:
                    alleles = [ref_b, alts[0]]
                elif K == 3:
                    if snp_rot % 4 == 3:
                        alleles = [ref_b, alts[0], alts[1]]
                    else:
                        u = snp_rot % 3
                        alleles = [ref_b, ref_b, ref_b]
                        alleles[u] = alts[0]
                else:  # K == 4
                    mode = snp_rot % 10
                    if mode < 5:
                        u = snp_rot % 4
                        alleles = [ref_b] * 4
                        alleles[u] = alts[0]
                    elif mode < 8:
                        pair = [(0, 1), (0, 2), (0, 3)][mode - 5]
                        alleles = [ref_b] * 4
                        alleles[pair[0]] = alts[0]
                        alleles[pair[1]] = alts[0]
                    else:
                        alleles = [ref_b, alts[0], alts[1], alts[2]]
                snp_rot += 1
                for h in range(K):
                    msa_cols[h].append(alleles[h])
                me = len(msa_cols[0])
                var_msa_meta.append((vid_counter, "snp", ms, me))
                vid_counter += 1

            elif kind == "indel":
                # Ensure flank before & after don't match indel first/last base
                prev_b = msa_cols[0][-1] if msa_cols[0] else "A"
                next_b = backbone[p + 1] if p + 1 < L else "T"
                ind_len = int(rng.integers(2, 6))
                ins_bases = []
                for idx in range(ind_len):
                    forb = set()
                    if idx == 0:
                        forb.add(prev_b)
                    if idx == ind_len - 1:
                        forb.add(next_b)
                    if ins_bases:
                        forb.add(ins_bases[-1])
                    cands = [b for b in BASES if b not in forb]
                    ins_bases.append(cands[int(rng.integers(0, len(cands)))])
                # Choose which haplotypes carry the insertion
                if K == 2:
                    carriers = {0} if (vid_counter % 2 == 0) else {1}
                else:
                    carriers = {vid_counter % K}
                for c_base in ins_bases:
                    for h in range(K):
                        msa_cols[h].append(c_base if h in carriers else "-")
                me = len(msa_cols[0])
                var_msa_meta.append((vid_counter, "indel", ms, me))
                vid_counter += 1

            elif kind == "hp_var":
                # Homopolymer length variant: short=6 vs long=8 or 9
                prev_b = msa_cols[0][-1] if msa_cols[0] else "A"
                next_b = backbone[p + 1] if p + 1 < L else "T"
                cands = [b for b in BASES if b != prev_b and b != next_b]
                hb = cands[int(rng.integers(0, len(cands)))]
                short_len = 6
                delta = int(rng.integers(2, 4))  # +2 or +3
                long_len = short_len + delta
                if K == 2:
                    long_haps = {0} if (vid_counter % 2 == 0) else {1}
                else:
                    long_haps = {vid_counter % K}
                for idx in range(long_len):
                    for h in range(K):
                        if idx < short_len or h in long_haps:
                            msa_cols[h].append(hb)
                        else:
                            msa_cols[h].append("-")
                me = len(msa_cols[0])
                var_msa_meta.append((vid_counter, "hp_var", ms, me))
                vid_counter += 1

        elif p in hp_backbone:
            hb, hlen, bstrand = hp_backbone[p]
            # Make sure flanking bases differ from hb
            if msa_cols[0] and msa_cols[0][-1] == hb:
                alt = [b for b in BASES if b != hb][0]
                for h in range(K):
                    msa_cols[h][-1] = alt
            ms = len(msa_cols[0])
            for _ in range(hlen):
                for h in range(K):
                    msa_cols[h].append(hb)
            me = len(msa_cols[0])
            # Also fix next backbone base if it equals hb
            if p + 1 < L and backbone[p + 1] == hb:
                backbone[p + 1] = [b for b in BASES if b != hb][0]
            hp_tracts_msa.append((ms, me, hb, bstrand))

        else:
            col_idx = len(msa_cols[0])
            b = backbone[p]
            for h in range(K):
                msa_cols[h].append(b)
            if p in hotspots_bb:
                hotspots_msa[col_idx] = hotspots_bb[p]

    msa_len = len(msa_cols[0])
    hap_seqs: List[str] = []
    msa_to_hap_pos: List[List[int]] = []
    for h in range(K):
        seq_chars = []
        m2h = [-1] * msa_len
        pos = 0
        for c, ch in enumerate(msa_cols[h]):
            if ch != "-":
                m2h[c] = pos
                seq_chars.append(ch)
                pos += 1
        hap_seqs.append("".join(seq_chars))
        msa_to_hap_pos.append(m2h)

    # Build VariantSite objects with exact haplotype spans and 2bp flanks
    variants: List[VariantSite] = []
    for vid, kind, ms, me in var_msa_meta:
        hap_spans = []
        alleles = []
        for h in range(K):
            # Find first non-gap at or after ms, and last non-gap before me
            # Actually compute exact hap coordinate of ms (number of non-gap bases before ms)
            # Use preceding non-gap position + 1!
            hs = None
            for c in range(ms - 1, -1, -1):
                if msa_to_hap_pos[h][c] >= 0:
                    hs = msa_to_hap_pos[h][c] + 1
                    break
            if hs is None:
                hs = 0
            he = hs
            for c in range(ms, me):
                if msa_cols[h][c] != "-":
                    he += 1
            hap_spans.append((hs, he))
            alleles.append(hap_seqs[h][hs:he])
        hs0, he0 = hap_spans[0]
        flank_l = hap_seqs[0][hs0 - 2 : hs0]
        flank_r = hap_seqs[0][he0 : he0 + 2]
        variants.append(
            VariantSite(
                vid=vid,
                kind=kind,
                locus_start=ms,
                locus_end=me,
                hap_spans=hap_spans,
                alleles=alleles,
                flank_l=flank_l,
                flank_r=flank_r,
            )
        )

    return (
        msa_cols,
        msa_len,
        hap_seqs,
        msa_to_hap_pos,
        variants,
        hp_tracts_msa,
        hotspots_msa,
    )


@dataclass
class SimRead:
    read_id: str
    role: int  # 0=core, 1=neighbor
    hap: int
    genomic_strand: str
    msa_start: int
    msa_end: int
    seq: str
    qual: str
    emit: List[str]  # length = msa_end - msa_start, in genomic '+' order
    emit_offset: List[int]  # prefix sum of len(emit[i]) in genomic '+' order, len = msa_end - msa_start + 1
    single_base: np.ndarray  # uint8[msa_end - msa_start]: ASCII base if len(emit[i])==1 else 0
    read_pos_to_msa: List[int]
    read_pos_to_hap: List[int]
    sv_window_msa: Optional[Tuple[int, int]] = None


def _qchar(val: float) -> str:
    q = int(round(val))
    q = max(5, min(36, q))
    return chr(q + 33)


def _simulate_read(
    read_id: str,
    role: int,
    hap: int,
    genomic_strand: str,
    msa_start: int,
    msa_end: int,
    spec: RegimeSpec,
    msa_cols: List[List[str]],
    msa_to_hap_pos: List[List[int]],
    variants: List[VariantSite],
    hp_tracts_msa: List[Tuple[int, int, str, str]],
    hotspots_msa: Dict[int, Tuple[str, str]],
    rng: np.random.Generator,
    chimeric_hap2: Optional[int] = None,
    chimeric_bp_msa: Optional[int] = None,
    sv_inject_msa: Optional[Tuple[int, int, str]] = None,  # (msa_pos, sv_len, 'D'|'I')
) -> SimRead:
    """Simulate a single Nanopore Simplex-like read in genomic '+' orientation, then RC if '-'."""
    n_cols = msa_end - msa_start
    emit: List[str] = [""] * n_cols
    q_emit: List[str] = [""] * n_cols

    # Map homopolymer columns
    hp_start_map: Dict[int, Tuple[int, str, str]] = {}
    hp_cols_set = set()
    for ms, me, hb, bstrand in hp_tracts_msa:
        if ms >= msa_start and me <= msa_end:
            hp_start_map[ms] = (me, hb, bstrand)
            for c in range(ms, me):
                hp_cols_set.add(c)

    # Map SNP positions for target_snp_err on core reads
    snp_col_to_alts: Dict[int, List[str]] = {}
    if role == 0 and spec.target_snp_err > 0.0:
        for v in variants:
            if v.kind == "snp":
                snp_col_to_alts[v.locus_start] = list(set(v.alleles))

    # Map SV decoy injection (on neighbor reads only)
    sv_del_cols = set()
    sv_ins_at: Optional[Tuple[int, str]] = None
    if sv_inject_msa is not None:
        sv_pos, sv_len, sv_kind = sv_inject_msa
        if sv_kind == "D":
            for c in range(sv_pos, min(msa_end - 50, sv_pos + sv_len)):
                sv_del_cols.add(c)
        else:
            ins_seq = "".join(BASES[int(x)] for x in rng.integers(0, 4, size=sv_len))
            sv_ins_at = (sv_pos, ins_seq)

    c = msa_start
    while c < msa_end:
        idx = c - msa_start
        cur_hap = hap if (chimeric_hap2 is None or c < chimeric_bp_msa) else chimeric_hap2

        if c in sv_del_cols:
            emit[idx] = ""
            q_emit[idx] = ""
            c += 1
            continue

        # Handle planted homopolymer tract as a unit
        if c in hp_start_map:
            me, hb, bstrand = hp_start_map[c]
            hlen = me - c
            p_del_hp = spec.hp_bias_del if genomic_strand == bstrand else spec.hp_clean_del
            del_cnt = 0
            if rng.random() < p_del_hp:
                del_cnt = 1
                if genomic_strand == bstrand and rng.random() < 0.06 and hlen >= 7:
                    del_cnt = 2
            # Overlapping quality distributions across strands
            q_mean = 17.5 if genomic_strand == bstrand else 19.0
            for j in range(hlen):
                if j < del_cnt:
                    emit[idx + j] = ""
                    q_emit[idx + j] = ""
                else:
                    emit[idx + j] = hb
                    q_emit[idx + j] = _qchar(rng.normal(q_mean, 3.5))
            c = me
            continue

        ref_ch = msa_cols[cur_hap][c]
        if ref_ch == "-":
            emit[idx] = ""
            q_emit[idx] = ""
            c += 1
            continue

        # Check strand-biased hotspot
        if c in hotspots_msa:
            err_a, bstrand = hotspots_msa[c]
            p_err = spec.hotspot_bias_rate if genomic_strand == bstrand else spec.hotspot_clean_rate
            if rng.random() < p_err:
                if err_a == "*":
                    emit[idx] = ""
                    q_emit[idx] = ""
                else:
                    emit[idx] = err_a
                    # Overlapping quality distribution with normal bases
                    q_emit[idx] = _qchar(rng.normal(17.5, 3.8))
                c += 1
                continue

        # Elevated target-read SNP error on core reads (e.g. sparse interior regimes)
        if role == 0 and c in snp_col_to_alts and rng.random() < spec.target_snp_err:
            other_alleles = [a for a in snp_col_to_alts[c] if a != ref_ch]
            if other_alleles:
                emit[idx] = other_alleles[int(rng.integers(0, len(other_alleles)))]
                q_emit[idx] = _qchar(rng.normal(15.0, 3.5))
                c += 1
                continue

        # Normal background Simplex sequencing error
        u = rng.random()
        if u < spec.p_del:
            emit[idx] = ""
            q_emit[idx] = ""
        elif u < spec.p_del + spec.p_sub:
            alts = [b for b in BASES if b != ref_ch]
            emit[idx] = alts[int(rng.integers(0, 3))]
            q_emit[idx] = _qchar(rng.normal(11.5, 3.0))
        else:
            emit[idx] = ref_ch
            q_emit[idx] = _qchar(rng.normal(20.5, 4.0))

        # Random 1-bp insertion after this base
        if rng.random() < spec.p_ins:
            ins_b = BASES[int(rng.integers(0, 4))]
            emit[idx] += ins_b
            q_emit[idx] += _qchar(rng.normal(11.0, 3.0))

        # SV decoy insertion
        if sv_ins_at is not None and c == sv_ins_at[0]:
            ins_seq = sv_ins_at[1]
            emit[idx] += ins_seq
            q_emit[idx] += "".join(_qchar(rng.normal(18.0, 3.0)) for _ in ins_seq)

        c += 1

    # Prefix sums of emitted bases in genomic '+' order & fast single-base uint8 array
    emit_offset = [0] * (n_cols + 1)
    single_base = np.zeros(n_cols, dtype=np.uint8)
    for i, s in enumerate(emit):
        ls = len(s)
        emit_offset[i + 1] = emit_offset[i] + ls
        if ls == 1:
            single_base[i] = ord(s)

    g_seq = "".join(emit)
    g_qual = "".join(q_emit)
    rlen = len(g_seq)

    # Map genomic read positions to MSA column and true haplotype position
    g_pos_to_msa = [0] * rlen
    g_pos_to_hap = [0] * rlen
    m2h = msa_to_hap_pos[hap]
    last_hp = 0
    for c_idx in range(msa_start, msa_end):
        if m2h[c_idx] >= 0:
            last_hp = m2h[c_idx]
        s0 = emit_offset[c_idx - msa_start]
        s1 = emit_offset[c_idx - msa_start + 1]
        for k in range(s0, s1):
            g_pos_to_msa[k] = c_idx
            g_pos_to_hap[k] = last_hp

    if genomic_strand == "+":
        seq = g_seq
        qual = g_qual
        read_pos_to_msa = g_pos_to_msa
        read_pos_to_hap = g_pos_to_hap
    else:
        seq = rc(g_seq)
        qual = g_qual[::-1]
        read_pos_to_msa = g_pos_to_msa[::-1]
        read_pos_to_hap = g_pos_to_hap[::-1]

    return SimRead(
        read_id=read_id,
        role=role,
        hap=hap,
        genomic_strand=genomic_strand,
        msa_start=msa_start,
        msa_end=msa_end,
        seq=seq,
        qual=qual,
        emit=emit,
        emit_offset=emit_offset,
        single_base=single_base,
        read_pos_to_msa=read_pos_to_msa,
        read_pos_to_hap=read_pos_to_hap,
    )


def _merge_ops(ops: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
    out: List[Tuple[str, int]] = []
    for op, l in ops:
        if l <= 0:
            continue
        if out and out[-1][0] == op:
            out[-1] = (op, out[-1][1] + l)
        else:
            out.append((op, l))
    return out


def _right_align_cigar(ops: List[Tuple[str, int]], tsub: str, qsub: str) -> List[Tuple[str, int]]:
    """Right-align interior I/D ops across identical bases (simulating '-' strand aligner shift)."""
    ops = [list(x) for x in ops]
    # Walk from right to left
    tpos = len(tsub)
    qpos = len(qsub)
    for i in range(len(ops) - 1, -1, -1):
        op, length = ops[i]
        if op in ("M", "=", "X"):
            tpos -= length
            qpos -= length
        else:
            if op == "I":
                qpos -= length
            else:
                tpos -= length
            if 0 < i < len(ops) - 1 and ops[i - 1][0] in ("M", "=", "X") and ops[i + 1][0] in ("M", "=", "X"):
                next_len = ops[i + 1][1]
                shift = 0
                if op == "I":
                    # Insert is qsub[qpos : qpos+length]; shift right while qsub[qpos+shift] == qsub[qpos+length+shift]
                    while shift < next_len and qsub[qpos + shift] == qsub[qpos + length + shift]:
                        shift += 1
                else:  # 'D'
                    while shift < next_len and tsub[tpos + shift] == tsub[tpos + length + shift]:
                        shift += 1
                if shift > 0:
                    # Only shift if ops[i-1] and ops[i+1] are '=' or 'M' (or re-encode cleanly)
                    if ops[i - 1][0] in ("M", "=") and ops[i + 1][0] in ("M", "="):
                        ops[i - 1][1] += shift
                        ops[i + 1][1] -= shift
                        tpos += shift
                        qpos += shift
    return _merge_ops([(op, l) for op, l in ops if l > 0])


def _build_paf_record(
    tread: SimRead,
    qread: SimRead,
    extended_cigar: bool,
    rev_right_align: bool,
    swap_to_asymmetric: bool,
    rng: np.random.Generator,
) -> Optional[str]:
    """Derive exact PAF record between tread (target) and qread (query) from MSA emissions."""
    ov_s = max(tread.msa_start, qread.msa_start)
    ov_e = min(tread.msa_end, qread.msa_end)
    if ov_e - ov_s < 4200:
        return None

    # Build genomic '+' oriented ops across [ov_s, ov_e)
    raw_ops: List[Tuple[str, int]] = []
    t_off0 = ov_s - tread.msa_start
    q_off0 = ov_s - qread.msa_start
    t_emit = tread.emit
    q_emit = qread.emit

    for k in range(ov_e - ov_s):
        ts = t_emit[t_off0 + k]
        qs = q_emit[q_off0 + k]
        nt = len(ts)
        nq = len(qs)
        m = nt if nt < nq else nq
        for j in range(m):
            op = "=" if ts[j] == qs[j] else "X"
            if raw_ops and raw_ops[-1][0] == op:
                raw_ops[-1] = (op, raw_ops[-1][1] + 1)
            else:
                raw_ops.append((op, 1))
        if nt > m:
            d = nt - m
            if raw_ops and raw_ops[-1][0] == "D":
                raw_ops[-1] = ("D", raw_ops[-1][1] + d)
            else:
                raw_ops.append(("D", d))
        elif nq > m:
            ins = nq - m
            if raw_ops and raw_ops[-1][0] == "I":
                raw_ops[-1] = ("I", raw_ops[-1][1] + ins)
            else:
                raw_ops.append(("I", ins))

    if not raw_ops:
        return None

    # Trim leading and trailing pure indels so alignment starts & ends with match/mismatch
    g_ts = tread.emit_offset[ov_s - tread.msa_start]
    g_te = tread.emit_offset[ov_e - tread.msa_start]
    g_qs = qread.emit_offset[ov_s - qread.msa_start]
    g_qe = qread.emit_offset[ov_e - qread.msa_start]

    lead = 0
    while lead < len(raw_ops) and raw_ops[lead][0] in ("I", "D"):
        if raw_ops[lead][0] == "D":
            g_ts += raw_ops[lead][1]
        else:
            g_qs += raw_ops[lead][1]
        lead += 1
    trail = len(raw_ops)
    while trail > lead and raw_ops[trail - 1][0] in ("I", "D"):
        if raw_ops[trail - 1][0] == "D":
            g_te -= raw_ops[trail - 1][1]
        else:
            g_qe -= raw_ops[trail - 1][1]
        trail -= 1

    ops = raw_ops[lead:trail]
    if not ops:
        return None

    tlen = len(tread.seq)
    qlen = len(qread.seq)

    if tread.genomic_strand == "+":
        tstart, tend = g_ts, g_te
        if qread.genomic_strand == "+":
            paf_strand = "+"
            qstart, qend = g_qs, g_qe
        else:
            paf_strand = "-"
            qstart, qend = qlen - g_qe, qlen - g_qs
    else:
        tstart, tend = tlen - g_te, tlen - g_ts
        ops = ops[::-1]
        if qread.genomic_strand == "-":
            paf_strand = "+"
            qstart, qend = qlen - g_qe, qlen - g_qs
        else:
            paf_strand = "-"
            qstart, qend = g_qs, g_qe

    if tend - tstart < 4096 or qend - qstart < 4096:
        return None

    # Optional reverse-strand right-alignment to exercise fix_cigar
    if rev_right_align and paf_strand == "-":
        tsub = tread.seq[tstart:tend]
        qsub = rc(qread.seq[qstart:qend])
        ops = _right_align_cigar(ops, tsub, qsub)

    if not extended_cigar:
        ops = _merge_ops([("M" if op in ("=", "X") else op, l) for op, l in ops])

    nmatch = sum(l for op, l in ops if op in ("=", "M"))
    alnlen = sum(l for _, l in ops)

    if swap_to_asymmetric:
        # Emit swapped record with tread as qname and qread as tname
        swapped = []
        for op, l in ops:
            if op == "I":
                swapped.append(("D", l))
            elif op == "D":
                swapped.append(("I", l))
            else:
                swapped.append((op, l))
        if paf_strand == "-":
            swapped = swapped[::-1]
        cigar_str = "".join(f"{l}{op}" for op, l in swapped)
        if extended_cigar:
            # Place cg:Z: in middle of optional tags
            tags = f"NM:i:{alnlen - nmatch}\tcg:Z:{cigar_str}\tAS:i:{nmatch}\ttp:A:P"
        else:
            tags = f"cg:Z:{cigar_str}"
        return (
            f"{tread.read_id}\t{tlen}\t{tstart}\t{tend}\t{paf_strand}\t"
            f"{qread.read_id}\t{qlen}\t{qstart}\t{qend}\t{nmatch}\t{alnlen}\t60\t{tags}"
        )
    else:
        cigar_str = "".join(f"{l}{op}" for op, l in ops)
        if extended_cigar:
            tags = f"NM:i:{alnlen - nmatch}\tcg:Z:{cigar_str}\tAS:i:{nmatch}\ttp:A:P"
        else:
            tags = f"cg:Z:{cigar_str}"
        return (
            f"{qread.read_id}\t{qlen}\t{qstart}\t{qend}\t{paf_strand}\t"
            f"{tread.read_id}\t{tlen}\t{tstart}\t{tend}\t{nmatch}\t{alnlen}\t60\t{tags}"
        )


# ---- Exact Reference Section 3 Window Validity Oracle ----

def _parse_cigar_py(cigar_str: str) -> List[Tuple[str, int]]:
    ops = []
    num = 0
    for ch in cigar_str:
        if "0" <= ch <= "9":
            num = num * 10 + (ord(ch) - 48)
        else:
            ops.append((ch, num))
            num = 0
    return ops


def _normalize_cigar_py(ops: List[Tuple[str, int]], is_target: bool, strand: str) -> List[Tuple[str, int]]:
    mapped = [("M" if op in ("=", "X") else op, l) for op, l in ops]
    if not is_target:
        swapped = [("D" if op == "I" else ("I" if op == "D" else op), l) for op, l in mapped]
        if strand == "-":
            swapped.reverse()
        mapped = swapped
    return _merge_ops(mapped)


def _fix_cigar_py(ops: List[Tuple[str, int]], target: str, query: str) -> Tuple[List[Tuple[str, int]], int, int]:
    cigar = [list(x) for x in ops]
    tpos = 0
    qpos = 0
    for i in range(len(cigar)):
        op, length = cigar[i]
        if op == "M":
            tpos += length
            qpos += length
        else:
            if 0 < i < len(cigar) - 1 and cigar[i - 1][0] == "M" and cigar[i + 1][0] == "M":
                prev_len = cigar[i - 1][1]
                l = 0
                if op == "I":
                    while l < prev_len and query[qpos - 1 - l] == query[qpos + length - 1 - l]:
                        l += 1
                else:
                    while l < prev_len and target[tpos - 1 - l] == target[tpos + length - 1 - l]:
                        l += 1
                if l > 0:
                    cigar[i - 1][1] -= l
                    cigar[i + 1][1] += l
                    tpos -= l
                    qpos -= l
            if op == "I":
                qpos += length
            else:
                tpos += length
    is_start = True
    tshift = 0
    qshift = 0
    kept = []
    for op, length in cigar:
        if is_start:
            if op == "M" and length > 0:
                is_start = False
                kept.append((op, length))
            elif op == "M":
                continue
            elif op == "I":
                is_start = False
                qshift = length
                continue
            elif op == "D":
                is_start = False
                tshift = length
                continue
        elif length > 0:
            kept.append((op, length))
    return _merge_ops(kept), tshift, qshift


def compute_exact_valid_windows(
    reads_map: Dict[str, str],
    core_ids: List[str],
    paf_lines: List[str],
    window_size: int,
    max_overlaps: int = 96,
) -> Dict[str, List[int]]:
    """Exact Contract S3 reference oracle for per-core-read valid window indices (n_alns >= 2)."""
    core_set = set(core_ids)
    # Deduplicated records per target: (tid, qid) -> (tstart, tend, qstart, qend, strand, ops)
    seen = set()
    by_target: Dict[str, List[Tuple[str, int, int, int, int, str, List[Tuple[str, int]]]]] = {
        cid: [] for cid in core_ids
    }

    for line in paf_lines:
        if not line.strip():
            continue
        parts = line.strip().split("\t")
        if len(parts) < 12:
            continue
        qname = parts[0]
        qstart, qend = int(parts[2]), int(parts[3])
        strand = parts[4]
        tname = parts[5]
        tstart, tend = int(parts[7]), int(parts[8])
        if qname == tname or qname not in reads_map or tname not in reads_map:
            continue
        cigar_str = None
        for tag in parts[12:]:
            if tag.startswith("cg:Z:"):
                cigar_str = tag[5:]
                break
        if not cigar_str:
            continue
        raw_ops = _parse_cigar_py(cigar_str)
        # Direct: tname is target
        if tname in core_set and (tname, qname) not in seen:
            seen.add((tname, qname))
            norm_ops = _normalize_cigar_py(raw_ops, True, strand)
            by_target[tname].append((qname, tstart, tend, qstart, qend, strand, norm_ops))
        # Asymmetric: qname is target
        if qname in core_set and (qname, tname) not in seen:
            seen.add((qname, tname))
            norm_ops = _normalize_cigar_py(raw_ops, False, strand)
            by_target[qname].append((tname, qstart, qend, tstart, tend, strand, norm_ops))

    edge_thresh = int(0.1 * window_size)
    result: Dict[str, List[int]] = {}
    for cid in core_ids:
        tseq = reads_map[cid]
        L = len(tseq)
        n_w = (L + window_size - 1) // window_size
        counts = [0] * n_w
        for qname, tstart, tend, qstart, qend, strand, norm_ops in by_target[cid]:
            if tend - tstart < window_size:
                continue
            qseq_full = reads_map[qname]
            tsub = tseq[tstart:tend]
            qsub = qseq_full[qstart:qend] if strand == "+" else rc(qseq_full[qstart:qend])
            fixed_ops, tshift, _qshift = _fix_cigar_py(norm_ops, tsub, qsub)

            # Determine which windows are covered by [tstart, tend)
            # And check clipped I/D > 30 per window
            tpos = tstart + tshift
            # Track max_indel per window
            win_has_sv = [False] * n_w
            for op, length in fixed_ops:
                if op == "M":
                    tpos += length
                elif op == "I":
                    # Belongs to window of previous target base (tpos - 1) if tpos > 0 else 0
                    w_idx = min(n_w - 1, max(0, (tpos - 1) // window_size))
                    if length > 30:
                        win_has_sv[w_idx] = True
                elif op == "D":
                    # Deletion spans [tpos, tpos + length) across windows
                    rem = length
                    cur = tpos
                    while rem > 0:
                        w_idx = cur // window_size
                        w_end = min(L, (w_idx + 1) * window_size)
                        clipped = min(rem, w_end - cur)
                        if w_idx < n_w and clipped > 30:
                            win_has_sv[w_idx] = True
                        cur += clipped
                        rem -= clipped
                    tpos += length

            for w in range(n_w):
                start_ok = (tstart < edge_thresh) if w == 0 else (tstart <= w * window_size)
                end_ok = (tend > L - edge_thresh) if w == n_w - 1 else (tend >= (w + 1) * window_size)
                if start_ok and end_ok and not win_has_sv[w]:
                    counts[w] = min(max_overlaps, counts[w] + 1)

        result[cid] = [w for w in range(n_w) if counts[w] >= 2]
    return result


def generate_regime(spec: RegimeSpec, out_dir: Path) -> Tuple[Path, Path, Path, RegimeTruth]:
    """Generate FASTQ, PAF, cluster TSV, and exact ground truth for one regime."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(spec.seed)

    (
        msa_cols,
        msa_len,
        hap_seqs,
        msa_to_hap_pos,
        variants,
        hp_tracts_msa,
        hotspots_msa,
    ) = _build_locus(spec, rng)

    K = spec.k_haps
    weights = np.array(spec.hap_weights, dtype=np.float64)
    weights = weights / weights.sum()

    # Assign haplotypes for core reads (guarantee >= 3 per hap if K >= 2)
    core_haps: List[int] = []
    if K == 1:
        core_haps = [0] * spec.n_core
    else:
        min_per_hap = min(3, spec.n_core // K)
        for h in range(K):
            core_haps.extend([h] * min_per_hap)
        rem = spec.n_core - len(core_haps)
        if rem > 0:
            extra = rng.choice(K, size=rem, p=weights).tolist()
            core_haps.extend(extra)
        rng.shuffle(core_haps)

    # Assign haplotypes for neighbor reads proportionally to weights (exact deterministic counts)
    neigh_haps: List[int] = []
    if K == 1:
        neigh_haps = [0] * spec.n_neighbor
    else:
        exact_counts = [max(2, int(round(w * spec.n_neighbor))) for w in weights]
        while sum(exact_counts) > spec.n_neighbor:
            idx = int(np.argmax(exact_counts))
            exact_counts[idx] -= 1
        while sum(exact_counts) < spec.n_neighbor:
            idx = int(np.argmax(weights))
            exact_counts[idx] += 1
        for h, cnt in enumerate(exact_counts):
            neigh_haps.extend([h] * cnt)
        rng.shuffle(neigh_haps)

    # Assign deterministic strand counts per haplotype to avoid unlucky zero-strand draws
    def build_strand_queues(haps_list: List[int]) -> Dict[int, List[str]]:
        by_h: Dict[int, int] = {}
        for h in haps_list:
            by_h[h] = by_h.get(h, 0) + 1
        queues: Dict[int, List[str]] = {}
        for h, cnt in by_h.items():
            p_fwd = spec.hap_fwd_probs[h] if spec.hap_fwd_probs is not None else spec.global_fwd_prob
            n_fwd = int(round(p_fwd * cnt))
            if cnt >= 4:
                n_fwd = max(1, min(cnt - 1, n_fwd))
            q = ["+"] * n_fwd + ["-"] * (cnt - n_fwd)
            rng.shuffle(q)
            queues[h] = q
        return queues

    core_strands = build_strand_queues(core_haps)
    neigh_strands = build_strand_queues(neigh_haps)

    all_reads: List[SimRead] = []
    # Core reads: length ~17,500..21,500 bp (4-5 windows), well-centered in locus
    for i, h in enumerate(core_haps):
        rid = f"{spec.name}_c{i:02d}"
        span = int(rng.integers(17800, min(msa_len - 1800, 21200)))
        ms = int(rng.integers(600, max(601, msa_len - span - 600)))
        me = ms + span
        strand = core_strands[h].pop()
        sr = _simulate_read(
            read_id=rid,
            role=0,
            hap=h,
            genomic_strand=strand,
            msa_start=ms,
            msa_end=me,
            spec=spec,
            msa_cols=msa_cols,
            msa_to_hap_pos=msa_to_hap_pos,
            variants=variants,
            hp_tracts_msa=hp_tracts_msa,
            hotspots_msa=hotspots_msa,
            rng=rng,
        )
        all_reads.append(sr)

    # Neighbor reads: long spanning reads (21,000..msa_len-200) for high full-window overlap coverage
    n_chim = int(round(spec.chimeric_frac * spec.n_neighbor))
    chim_indices = set(rng.choice(spec.n_neighbor, size=n_chim, replace=False).tolist()) if n_chim > 0 else set()

    for j, h in enumerate(neigh_haps):
        rid = f"{spec.name}_n{j:02d}"
        ms = int(rng.integers(50, 500))
        me = int(rng.integers(msa_len - 500, msa_len - 50))
        strand = neigh_strands[h].pop()
        c_hap2 = None
        c_bp = None
        if j in chim_indices and K >= 2:
            other_hs = [hh for hh in range(K) if hh != h]
            c_hap2 = other_hs[int(rng.integers(0, len(other_hs)))]
            if spec.chimeric_late_only:
                frac = float(rng.uniform(0.55, 0.76))
            else:
                frac = float(rng.uniform(0.38, 0.74))
            c_bp = int(ms + frac * (me - ms))

        sv_inj = None
        if spec.sv_decoy_frac > 0.0 and rng.random() < spec.sv_decoy_frac:
            sv_pos = int(rng.integers(ms + 2500, me - 2500))
            sv_len = int(rng.integers(36, 45))
            sv_kind = "D" if rng.random() < 0.5 else "I"
            sv_inj = (sv_pos, sv_len, sv_kind)

        sr = _simulate_read(
            read_id=rid,
            role=1,
            hap=h,
            genomic_strand=strand,
            msa_start=ms,
            msa_end=me,
            spec=spec,
            msa_cols=msa_cols,
            msa_to_hap_pos=msa_to_hap_pos,
            variants=variants,
            hp_tracts_msa=hp_tracts_msa,
            hotspots_msa=hotspots_msa,
            rng=rng,
            chimeric_hap2=c_hap2,
            chimeric_bp_msa=c_bp,
            sv_inject_msa=sv_inj,
        )
        all_reads.append(sr)

    core_reads_list = [r for r in all_reads if r.role == 0]
    neigh_reads_list = [r for r in all_reads if r.role == 1]

    # Optionally choose interior dropout window for first `n_dropout_reads` core reads
    dropout_plan: Dict[str, Tuple[int, str]] = {}  # core_rid -> (drop_wid, mode)
    if spec.n_dropout_reads > 0:
        for idx_d in range(min(spec.n_dropout_reads, len(core_reads_list))):
            cr = core_reads_list[idx_d]
            n_w = (len(cr.seq) + spec.window_size - 1) // spec.window_size
            if n_w >= 4:
                drop_wid = 1 if idx_d % 2 == 0 else 2
                mode = "sv" if (spec.sv_induced_dropout and idx_d % 2 == 1) else "cov"
                dropout_plan[cr.read_id] = (drop_wid, mode)

    # Generate PAF alignments
    paf_lines: List[str] = []
    # Pair core reads with all neighbor reads (and with other core reads not in dropout)
    for cr in core_reads_list:
        drop_info = dropout_plan.get(cr.read_id, None)
        # If dropout is planned on window drop_wid of cr:
        # We split the query pool into left-flank (covering windows < drop_wid) and
        # right-flank (covering windows > drop_wid), or inject a 40bp SV inside drop_wid!
        drop_wid = drop_info[0] if drop_info else -1
        drop_mode = drop_info[1] if drop_info else ""

        # Compute MSA span of cr's drop_wid
        if drop_wid >= 0:
            w_s = drop_wid * spec.window_size
            w_e = min(len(cr.seq) - 1, (drop_wid + 1) * spec.window_size - 1)
            m0 = cr.read_pos_to_msa[w_s]
            m1 = cr.read_pos_to_msa[w_e]
            drop_msa_lo, drop_msa_hi = (min(m0, m1), max(m0, m1))
        else:
            drop_msa_lo, drop_msa_hi = -1, -1

        for q_idx, qr in enumerate(all_reads):
            if qr.read_id == cr.read_id:
                continue
            # Avoid core-to-core overlaps involving dropout core reads so dropout stays clean
            if qr.role == 0 and (cr.read_id in dropout_plan or qr.read_id in dropout_plan):
                continue
            # Avoid symmetric duplicate pair emission when both are core reads if asymmetric_paf
            if qr.role == 0 and spec.asymmetric_paf and qr.read_id < cr.read_id:
                continue

            use_qr = qr
            if drop_wid >= 0:
                if drop_mode == "cov":
                    # Only emit clipped alignment avoiding drop_wid:
                    # Keep 1 read spanning across (n_alns = 1 < 2 -> still invalid!),
                    # rest end before drop_wid (even q_idx) or start after drop_wid (odd q_idx)
                    if q_idx == 0:
                        pass
                    elif q_idx % 2 == 0:
                        # Clip query to end before drop_msa_lo + 100
                        clip_end = min(qr.msa_end, drop_msa_lo + 100)
                        if clip_end - qr.msa_start < 4300:
                            continue
                        use_qr = _slice_sim_read(qr, qr.msa_start, clip_end)
                    else:
                        clip_start = max(qr.msa_start, drop_msa_hi - 100)
                        if qr.msa_end - clip_start < 4300:
                            continue
                        use_qr = _slice_sim_read(qr, clip_start, qr.msa_end)
                elif drop_mode == "sv":
                    # Keep 1 read clean; for all others, construct a temporary copy with a 40bp D
                    # strictly inside drop_wid (so >30bp filter drops it ONLY from drop_wid!)
                    if q_idx > 0:
                        sv_c = (drop_msa_lo + drop_msa_hi) // 2 - 20
                        # Instead of mutating FASTQ, we only allow this on dedicated SV-dropout
                        # — actually PAF must match FASTQ sequence! So let's use cov-clip here OR
                        # build a real FASTQ neighbor read with the SV!
                        # Better: cov-clip is 100% sequence-consistent with FASTQ, and we test SV
                        # window-level dropout using dedicated FASTQ neighbor reads below!
                        clip_end = min(qr.msa_end, drop_msa_lo + 100)
                        clip_start = max(qr.msa_start, drop_msa_hi - 100)
                        if q_idx % 2 == 0 and clip_end - qr.msa_start >= 4300:
                            use_qr = _slice_sim_read(qr, qr.msa_start, clip_end)
                        elif qr.msa_end - clip_start >= 4300:
                            use_qr = _slice_sim_read(qr, clip_start, qr.msa_end)
                        else:
                            continue

            swap_asym = spec.asymmetric_paf and (rng.random() < 0.50)
            # Note: if use_qr was sliced (different coordinates), map its coordinates back onto qr's full FASTQ!
            rec = _build_paf_record_sliced(
                tread=cr,
                qread=qr,
                ov_s_override=max(cr.msa_start, use_qr.msa_start),
                ov_e_override=min(cr.msa_end, use_qr.msa_end),
                extended_cigar=spec.extended_cigar,
                rev_right_align=spec.rev_right_align,
                swap_to_asymmetric=swap_asym,
                rng=rng,
            )
            if rec is not None:
                paf_lines.append(rec)

    # Also add a few deliberate duplicate PAF records (testing first-wins deduplication) in asymmetric regimes
    if spec.asymmetric_paf and len(paf_lines) >= 10:
        for dup_idx in range(min(6, len(paf_lines))):
            orig = paf_lines[dup_idx]
            parts = orig.split("\t")
            # Replace the cg:Z: tag specifically so every PAF record remains valid with one cg:Z: tag
            for ti in range(12, len(parts)):
                if parts[ti].startswith("cg:Z:"):
                    parts[ti] = "cg:Z:100M50D100M"
                    break
            paf_lines.append("\t".join(parts))

    # Write FASTQ, cluster TSV, PAF
    fastq_path = out_dir / f"{spec.name}.fastq"
    paf_path = out_dir / f"{spec.name}.paf"
    cluster_path = out_dir / f"{spec.name}.cluster.tsv"

    with open(fastq_path, "w", encoding="utf-8") as fq:
        for r in all_reads:
            fq.write(f"@{r.read_id}\n{r.seq}\n+\n{r.qual}\n")

    with open(cluster_path, "w", encoding="utf-8") as cl:
        for r in all_reads:
            cl.write(f"{r.role}\t{r.read_id}\n")

    with open(paf_path, "w", encoding="utf-8") as pf:
        for ln in paf_lines:
            pf.write(ln + "\n")

    # Compute exact ground-truth valid windows via reference Section 3 oracle
    reads_map = {r.read_id: r.seq for r in all_reads}
    core_ids = [r.read_id for r in core_reads_list]
    valid_wins_map = compute_exact_valid_windows(
        reads_map=reads_map,
        core_ids=core_ids,
        paf_lines=paf_lines,
        window_size=spec.window_size,
        max_overlaps=96,
    )

    core_truths: Dict[str, CoreReadTruth] = {}
    for cr in core_reads_list:
        L = len(cr.seq)
        n_w = (L + spec.window_size - 1) // spec.window_size
        vw = valid_wins_map[cr.read_id]
        # Partition valid windows into maximal contiguous runs
        runs: List[Tuple[int, int, int, int]] = []
        if vw:
            rs_w = vw[0]
            prev_w = vw[0]
            w_runs = []
            for w in vw[1:]:
                if w == prev_w + 1:
                    prev_w = w
                else:
                    w_runs.append((rs_w, prev_w))
                    rs_w = w
                    prev_w = w
            w_runs.append((rs_w, prev_w))

            for ws, we in w_runs:
                t_s = ws * spec.window_size
                t_e = min((we + 1) * spec.window_size, L)
                h_coords = cr.read_pos_to_hap[t_s:t_e]
                hap_rs = min(h_coords)
                hap_re = max(h_coords) + 1
                runs.append((ws, we, hap_rs, hap_re))

        core_truths[cr.read_id] = CoreReadTruth(
            read_id=cr.read_id,
            hap=cr.hap,
            genomic_strand=cr.genomic_strand,
            read_len=L,
            read_pos_to_msa=cr.read_pos_to_msa,
            read_pos_to_hap=cr.read_pos_to_hap,
            valid_windows=vw,
            n_windows=n_w,
            expected_runs=runs,
        )

    truth = RegimeTruth(
        name=spec.name,
        k_haps=K,
        window_size=spec.window_size,
        hap_seqs=hap_seqs,
        variants=variants,
        core_reads=core_truths,
    )
    return fastq_path, paf_path, cluster_path, truth


def _slice_sim_read(qr: SimRead, new_ms: int, new_me: int) -> SimRead:
    """Lightweight view carrying only clipped [msa_start, msa_end) bounds."""
    return SimRead(
        read_id=qr.read_id,
        role=qr.role,
        hap=qr.hap,
        genomic_strand=qr.genomic_strand,
        msa_start=new_ms,
        msa_end=new_me,
        seq=qr.seq,
        qual=qr.qual,
        emit=qr.emit,
        emit_offset=qr.emit_offset,
        single_base=qr.single_base,
        read_pos_to_msa=qr.read_pos_to_msa,
        read_pos_to_hap=qr.read_pos_to_hap,
    )


def _build_paf_record_sliced(
    tread: SimRead,
    qread: SimRead,
    ov_s_override: int,
    ov_e_override: int,
    extended_cigar: bool,
    rev_right_align: bool,
    swap_to_asymmetric: bool,
    rng: np.random.Generator,
) -> Optional[str]:
    ov_s = ov_s_override
    ov_e = ov_e_override
    ov_len = ov_e - ov_s
    if ov_len < 4200:
        return None

    raw_ops: List[Tuple[str, int]] = []
    t_off0 = ov_s - tread.msa_start
    q_off0 = ov_s - qread.msa_start
    t_emit = tread.emit
    q_emit = qread.emit

    tb = tread.single_base[t_off0 : t_off0 + ov_len]
    qb = qread.single_base[q_off0 : q_off0 + ov_len]
    non_eq = np.flatnonzero((tb != qb) | (tb == 0))

    prev = 0
    for k_np in non_eq:
        k = int(k_np)
        if k > prev:
            run_eq = k - prev
            if raw_ops and raw_ops[-1][0] == "=":
                raw_ops[-1] = ("=", raw_ops[-1][1] + run_eq)
            else:
                raw_ops.append(("=", run_eq))
        ts = t_emit[t_off0 + k]
        qs = q_emit[q_off0 + k]
        nt = len(ts)
        nq = len(qs)
        m = nt if nt < nq else nq
        for j in range(m):
            op = "=" if ts[j] == qs[j] else "X"
            if raw_ops and raw_ops[-1][0] == op:
                raw_ops[-1] = (op, raw_ops[-1][1] + 1)
            else:
                raw_ops.append((op, 1))
        if nt > m:
            d = nt - m
            if raw_ops and raw_ops[-1][0] == "D":
                raw_ops[-1] = ("D", raw_ops[-1][1] + d)
            else:
                raw_ops.append(("D", d))
        elif nq > m:
            ins = nq - m
            if raw_ops and raw_ops[-1][0] == "I":
                raw_ops[-1] = ("I", raw_ops[-1][1] + ins)
            else:
                raw_ops.append(("I", ins))
        prev = k + 1

    if ov_len > prev:
        run_eq = ov_len - prev
        if raw_ops and raw_ops[-1][0] == "=":
            raw_ops[-1] = ("=", raw_ops[-1][1] + run_eq)
        else:
            raw_ops.append(("=", run_eq))

    if not raw_ops:
        return None

    g_ts = tread.emit_offset[ov_s - tread.msa_start]
    g_te = tread.emit_offset[ov_e - tread.msa_start]
    g_qs = qread.emit_offset[ov_s - qread.msa_start]
    g_qe = qread.emit_offset[ov_e - qread.msa_start]

    lead = 0
    while lead < len(raw_ops) and raw_ops[lead][0] in ("I", "D"):
        if raw_ops[lead][0] == "D":
            g_ts += raw_ops[lead][1]
        else:
            g_qs += raw_ops[lead][1]
        lead += 1
    trail = len(raw_ops)
    while trail > lead and raw_ops[trail - 1][0] in ("I", "D"):
        if raw_ops[trail - 1][0] == "D":
            g_te -= raw_ops[trail - 1][1]
        else:
            g_qe -= raw_ops[trail - 1][1]
        trail -= 1

    ops = raw_ops[lead:trail]
    if not ops:
        return None

    tlen = len(tread.seq)
    qlen = len(qread.seq)

    if tread.genomic_strand == "+":
        tstart, tend = g_ts, g_te
        if qread.genomic_strand == "+":
            paf_strand = "+"
            qstart, qend = g_qs, g_qe
        else:
            paf_strand = "-"
            qstart, qend = qlen - g_qe, qlen - g_qs
    else:
        tstart, tend = tlen - g_te, tlen - g_ts
        ops = ops[::-1]
        if qread.genomic_strand == "-":
            paf_strand = "+"
            qstart, qend = qlen - g_qe, qlen - g_qs
        else:
            paf_strand = "-"
            qstart, qend = g_qs, g_qe

    if tend - tstart < 4096 or qend - qstart < 4096:
        return None

    if rev_right_align and paf_strand == "-":
        tsub = tread.seq[tstart:tend]
        qsub = rc(qread.seq[qstart:qend])
        ops = _right_align_cigar(ops, tsub, qsub)

    if not extended_cigar:
        ops = _merge_ops([("M" if op in ("=", "X") else op, l) for op, l in ops])

    nmatch = sum(l for op, l in ops if op in ("=", "M"))
    alnlen = sum(l for _, l in ops)

    if swap_to_asymmetric:
        swapped = []
        for op, l in ops:
            if op == "I":
                swapped.append(("D", l))
            elif op == "D":
                swapped.append(("I", l))
            else:
                swapped.append((op, l))
        if paf_strand == "-":
            swapped = swapped[::-1]
        cigar_str = "".join(f"{l}{op}" for op, l in swapped)
        tags = (
            f"NM:i:{alnlen - nmatch}\tcg:Z:{cigar_str}\tAS:i:{nmatch}\ttp:A:P"
            if extended_cigar
            else f"cg:Z:{cigar_str}"
        )
        return (
            f"{tread.read_id}\t{tlen}\t{tstart}\t{tend}\t{paf_strand}\t"
            f"{qread.read_id}\t{qlen}\t{qstart}\t{qend}\t{nmatch}\t{alnlen}\t60\t{tags}"
        )
    else:
        cigar_str = "".join(f"{l}{op}" for op, l in ops)
        tags = (
            f"NM:i:{alnlen - nmatch}\tcg:Z:{cigar_str}\tAS:i:{nmatch}\ttp:A:P"
            if extended_cigar
            else f"cg:Z:{cigar_str}"
        )
        return (
            f"{qread.read_id}\t{qlen}\t{qstart}\t{qend}\t{paf_strand}\t"
            f"{tread.read_id}\t{tlen}\t{tstart}\t{tend}\t{nmatch}\t{alnlen}\t60\t{tags}"
        )


def build_hidden_regime_specs() -> List[RegimeSpec]:
    """12 distinct adversarial genomic & Nanopore sequencing regimes covering Contract S6."""
    return [
        # R01: Balanced diploid baseline (SNPs + short indels + homopolymers)
        RegimeSpec(
            name="R01_diploid_balanced",
            seed=16301,
            k_haps=2,
            hap_weights=[0.50, 0.50],
            n_core=16,
            n_neighbor=40,
            n_snps=48,
            n_short_indels=6,
            n_hp_vars=4,
            n_homopolymers=28,
            hp_bias_del=0.72,
            hp_clean_del=0.15,
            n_hotspots=14,
            hotspot_bias_rate=0.76,
            global_fwd_prob=0.50,
        ),
        # R02: Severe diploid coverage skew (minority 18% -> tests max_overlaps=96 & minority phasing)
        RegimeSpec(
            name="R02_diploid_minority_18",
            seed=16302,
            k_haps=2,
            hap_weights=[0.82, 0.18],
            n_core=16,
            n_neighbor=52,
            n_snps=50,
            n_short_indels=6,
            n_hp_vars=4,
            n_homopolymers=28,
            hp_bias_del=0.74,
            hp_clean_del=0.15,
            n_hotspots=16,
            hotspot_bias_rate=0.78,
            global_fwd_prob=0.55,
        ),
        # R03: 3-copy paralogous segmental duplication with skewed copy abundance (52:30:18)
        RegimeSpec(
            name="R03_triploid_paralog_skew",
            seed=16303,
            k_haps=3,
            hap_weights=[0.52, 0.30, 0.18],
            n_core=18,
            n_neighbor=54,
            n_snps=56,
            n_short_indels=6,
            n_hp_vars=3,
            n_homopolymers=26,
            hp_bias_del=0.74,
            hp_clean_del=0.16,
            n_hotspots=16,
            hotspot_bias_rate=0.76,
            global_fwd_prob=0.52,
        ),
        # R04: 4-copy paralogous segmental duplication down to 17% minority (38:26:19:17)
        RegimeSpec(
            name="R04_tetraploid_paralog_17",
            seed=16304,
            k_haps=4,
            hap_weights=[0.38, 0.26, 0.19, 0.17],
            n_core=16,
            n_neighbor=60,
            n_snps=64,
            n_short_indels=6,
            n_hp_vars=3,
            n_homopolymers=24,
            hp_bias_del=0.72,
            hp_clean_del=0.15,
            n_hotspots=14,
            hotspot_bias_rate=0.76,
            global_fwd_prob=0.50,
        ),
        # R05: Haploid (K=1) with severe global strand skew (73:27), hotspots & homopolymer bias
        RegimeSpec(
            name="R05_haploid_strand_hotspots",
            seed=16305,
            k_haps=1,
            hap_weights=[1.0],
            n_core=16,
            n_neighbor=42,
            n_snps=0,
            n_short_indels=0,
            n_hp_vars=0,
            n_homopolymers=36,
            hp_bias_del=0.80,
            hp_clean_del=0.16,
            n_hotspots=24,
            hotspot_bias_rate=0.80,
            global_fwd_prob=0.73,
            rev_right_align=True,
        ),
        # R06: Coupled haplotype-strand skew (hap0=80% '+', hap1=80% '-') + hotspots
        RegimeSpec(
            name="R06_coupled_hap_strand_skew",
            seed=16306,
            k_haps=2,
            hap_weights=[0.50, 0.50],
            n_core=16,
            n_neighbor=48,
            n_snps=50,
            n_short_indels=5,
            n_hp_vars=3,
            n_homopolymers=28,
            hp_bias_del=0.76,
            hp_clean_del=0.16,
            n_hotspots=20,
            hotspot_bias_rate=0.78,
            hap_fwd_probs=[0.80, 0.20],
        ),
        # R07: Heavy homopolymer strand-asymmetric deletion bias + rev-strand right shift + indel variants
        RegimeSpec(
            name="R07_homopolymer_revshift_indels",
            seed=16307,
            k_haps=2,
            hap_weights=[0.62, 0.38],
            n_core=16,
            n_neighbor=46,
            n_snps=44,
            n_short_indels=10,
            n_hp_vars=8,
            n_homopolymers=42,
            hp_bias_del=0.80,
            hp_clean_del=0.17,
            n_hotspots=16,
            hotspot_bias_rate=0.78,
            global_fwd_prob=0.70,
            rev_right_align=True,
        ),
        # R08: Sparse interior windows (1-2 SNPs) + elevated target-read variant error (38%)
        RegimeSpec(
            name="R08_sparse_interior_target_err",
            seed=16308,
            k_haps=2,
            hap_weights=[0.60, 0.40],
            n_core=16,
            n_neighbor=44,
            n_snps=44,
            n_short_indels=4,
            n_hp_vars=2,
            n_homopolymers=24,
            hp_bias_del=0.74,
            hp_clean_del=0.15,
            n_hotspots=14,
            hotspot_bias_rate=0.76,
            global_fwd_prob=0.50,
            sparse_interior=True,
            target_snp_err=0.38,
        ),
        # R09: Chimeric query overlaps (46% chimeras with late breakpoints 55-76%)
        RegimeSpec(
            name="R09_chimeric_late_breakpoints",
            seed=16309,
            k_haps=2,
            hap_weights=[0.55, 0.45],
            n_core=16,
            n_neighbor=52,
            n_snps=52,
            n_short_indels=6,
            n_hp_vars=3,
            n_homopolymers=26,
            hp_bias_del=0.74,
            hp_clean_del=0.16,
            n_hotspots=16,
            hotspot_bias_rate=0.76,
            global_fwd_prob=0.50,
            chimeric_frac=0.46,
            chimeric_late_only=True,
        ),
        # R10: Extended =/X CIGAR + asymmetric PAF + 36-44bp SV decoys + dropout splits
        RegimeSpec(
            name="R10_extcigar_asympaf_sv_dropouts",
            seed=16310,
            k_haps=2,
            hap_weights=[0.60, 0.40],
            n_core=16,
            n_neighbor=48,
            n_snps=48,
            n_short_indels=6,
            n_hp_vars=4,
            n_homopolymers=28,
            hp_bias_del=0.75,
            hp_clean_del=0.16,
            n_hotspots=16,
            hotspot_bias_rate=0.78,
            global_fwd_prob=0.55,
            extended_cigar=True,
            asymmetric_paf=True,
            rev_right_align=True,
            sv_decoy_frac=0.25,
            n_dropout_reads=6,
        ),
        # R11: Triploid paralog + chimeras + sparse interior + target SNP error + ext CIGAR/asym PAF
        RegimeSpec(
            name="R11_triploid_chimeric_sparse",
            seed=16311,
            k_haps=3,
            hap_weights=[0.48, 0.32, 0.20],
            n_core=18,
            n_neighbor=56,
            n_snps=52,
            n_short_indels=5,
            n_hp_vars=3,
            n_homopolymers=24,
            hp_bias_del=0.74,
            hp_clean_del=0.16,
            n_hotspots=14,
            hotspot_bias_rate=0.76,
            global_fwd_prob=0.50,
            chimeric_frac=0.32,
            sparse_interior=True,
            target_snp_err=0.32,
            extended_cigar=True,
            asymmetric_paf=True,
        ),
        # R12: Combined full-stress high-complexity locus (all mechanisms active simultaneously)
        RegimeSpec(
            name="R12_full_stress_combined",
            seed=16312,
            k_haps=3,
            hap_weights=[0.46, 0.34, 0.20],
            n_core=18,
            n_neighbor=58,
            n_snps=54,
            n_short_indels=6,
            n_hp_vars=4,
            n_homopolymers=30,
            hp_bias_del=0.78,
            hp_clean_del=0.16,
            n_hotspots=18,
            hotspot_bias_rate=0.78,
            hap_fwd_probs=[0.78, 0.22, 0.50],
            chimeric_frac=0.28,
            sparse_interior=False,
            target_snp_err=0.25,
            extended_cigar=True,
            asymmetric_paf=True,
            rev_right_align=True,
            sv_decoy_frac=0.20,
            n_dropout_reads=4,
        ),
    ]
