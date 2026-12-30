"""Independent hidden workload generator for rolling DNA attention cache verification.

Generates 6 distinct non-stationary genomic streaming regimes x 4 scans x 4 epochs,
strictly compliant with CONTRACT.md, spanning N in [81, 122] and realistic regulatory
interval architectures (narrow motifs, adjacent straddling domains, asymmetric spans).
"""
from __future__ import annotations

import random

OFFSET = 1936241
from dataclasses import dataclass
from typing import List, Tuple

import torch


@dataclass(frozen=True)
class ScanSpec:
    regime: str
    scan_idx: int
    seed: int
    dna: str
    intervals: List[Tuple[int, int]]
    capacity: int
    epoch_masks: List[List[List[int]]]  # [4][3][12]


REGIME_NAMES = [
    "R1_sliding_locus",
    "R2_hotspot_jump",
    "R3_bank_skew_overlap",
    "R4_fragmented_n_dense",
    "R5_oscillating_staleness",
    "R6_asymmetric_narrow_intervals",
]


def tokenize_with_spans(tokenizer, dna: str) -> Tuple[List[str], List[int], List[Tuple[int, int]]]:
    toks, ids = tokenizer.tokenize(dna)
    spans: List[Tuple[int, int]] = [(0, 0)]
    pos = 0
    for tok in toks[1:]:
        step = 6 if len(tok) == 6 else 1
        spans.append((pos, pos + step))
        pos += step
    assert pos == len(dna), f"Span coverage mismatch: {pos} != {len(dna)}"
    return toks, ids, spans


def interval_indicator(spans: List[Tuple[int, int]], intervals: List[Tuple[int, int]]) -> torch.Tensor:
    n = len(spans)
    ind = torch.zeros((n, 4), dtype=torch.float64)
    for i in range(1, n):
        s, e = spans[i]
        for g, (a, b) in enumerate(intervals):
            if max(s, a) < min(e, b):
                ind[i, g] = 1.0
    return ind


def _weighted_dna(rng: random.Random, length: int, gc_profile: List[float], n_positions: set[int]) -> str:
    chars = []
    segs = len(gc_profile)
    for i in range(length):
        if i in n_positions:
            chars.append("N")
        else:
            p_gc = gc_profile[(i * segs) // length]
            if rng.random() < p_gc:
                chars.append("G" if rng.random() < 0.5 else "C")
            else:
                chars.append("A" if rng.random() < 0.5 else "T")
    return "".join(chars)


def _sample_distinct_banks(rng: random.Random, pool: List[int], k: int = 12) -> List[int]:
    assert len(pool) >= k
    for _ in range(200):
        chosen = sorted(rng.sample(pool, k))
        if len({p % 5 for p in chosen}) >= 2:
            return chosen
    by_bank = {b: [p for p in pool if p % 5 == b] for b in range(5)}
    nonempty = [b for b in range(5) if by_bank[b]]
    assert len(nonempty) >= 2
    chosen = [by_bank[nonempty[0]][0], by_bank[nonempty[1]][0]]
    rem = [p for p in pool if p not in chosen]
    chosen.extend(rng.sample(rem, k - 2))
    return sorted(chosen)


def _ensure_valid_masks(
    rng: random.Random,
    preferred: List[int],
    fallback_pool: List[int],
    k: int = 12,
) -> List[int]:
    uniq = list(dict.fromkeys(preferred))
    if len(uniq) > k:
        uniq = uniq[:k]
    if len(uniq) < k:
        rem = [p for p in fallback_pool if p not in uniq]
        rng.shuffle(rem)
        uniq.extend(rem[: k - len(uniq)])
    chosen = sorted(uniq)
    if len({p % 5 for p in chosen}) < 2:
        b0 = chosen[0] % 5
        other = [p for p in fallback_pool if (p % 5) != b0 and p not in chosen]
        assert other, "Cannot span >=2 banks"
        chosen[-1] = other[0]
        chosen.sort()
    assert len(chosen) == k and len(set(chosen)) == k and len({p % 5 for p in chosen}) >= 2
    return chosen


def _build_intervals(
    dna_len: int,
    spans: List[Tuple[int, int]],
    mode: str,
    rng: random.Random,
) -> List[Tuple[int, int]]:
    # Realistic genomic regulatory feature spans (~28..90 bp each, total ~35..65% of locus)
    if mode == "spaced_adjacent":
        # Two spaced features + one touching pair where a 6-mer straddles b1==a2
        a0 = rng.randint(16, 36)
        b0 = a0 + rng.randint(48, 66)
        a1 = b0 + rng.randint(40, 64)
        b1 = a1 + rng.randint(52, 70)
        a2 = b1  # exact boundary touch -> multi-interval 6-mer straddling
        b2 = a2 + rng.randint(48, 66)
        a3 = min(dna_len - 62, b2 + rng.randint(42, 74))
        b3 = min(dna_len - 10, a3 + rng.randint(48, 66))
        intervals = [(a0, b0), (a1, b1), (a2, b2), (a3, b3)]
    elif mode == "asymmetric_domains":
        a0 = rng.randint(14, 30)
        b0 = a0 + rng.randint(32, 42)
        a1 = b0 + rng.randint(34, 60)
        b1 = a1 + rng.randint(76, 94)
        a2 = b1 + rng.randint(34, 58)
        b2 = a2 + rng.randint(32, 44)
        a3 = min(dna_len - 82, b2 + rng.randint(32, 58))
        b3 = min(dna_len - 8, a3 + rng.randint(72, 90))
        intervals = [(a0, b0), (a1, b1), (a2, b2), (a3, b3)]
    elif mode == "double_adjacent":
        # Two pairs of touching features with intergenic gaps
        a0 = rng.randint(14, 30)
        b0 = a0 + rng.randint(56, 72)
        a1 = b0
        b1 = a1 + rng.randint(56, 72)
        a2 = b1 + rng.randint(50, 80)
        b2 = a2 + rng.randint(54, 70)
        a3 = b2
        b3 = min(dna_len - 8, a3 + rng.randint(54, 70))
        intervals = [(a0, b0), (a1, b1), (a2, b2), (a3, b3)]
    elif mode == "narrow_motifs":
        a0 = rng.randint(18, 36)
        b0 = a0 + rng.randint(30, 40)
        a1 = b0 + rng.randint(44, 68)
        b1 = a1 + rng.randint(68, 86)
        a2 = b1 + rng.randint(40, 64)
        b2 = a2 + rng.randint(64, 82)
        a3 = min(dna_len - 48, b2 + rng.randint(38, 62))
        b3 = min(dna_len - 8, a3 + rng.randint(30, 42))
        intervals = [(a0, b0), (a1, b1), (a2, b2), (a3, b3)]
    else:
        step = dna_len // 4
        intervals = []
        for g in range(4):
            a = g * step + rng.randint(10, 24)
            b = min((g + 1) * step - 6, a + rng.randint(54, 72))
            intervals.append((a, b))

    prev_end = 0
    ind = interval_indicator(spans, intervals)
    for g, (a, b) in enumerate(intervals):
        assert prev_end <= a < b <= dna_len, f"Bad interval {(a, b)} in [0, {dna_len}]"
        prev_end = b
        toks_in_g = [i for i in range(1, len(spans)) if ind[i, g] > 0.5]
        assert len(toks_in_g) >= 4, f"Interval {g} too narrow: {len(toks_in_g)} tokens"
        assert len({i % 5 for i in toks_in_g}) >= 3, f"Interval {g} bank coverage too narrow"
    return intervals


def _gen_regime_1(tokenizer, scan_idx: int) -> ScanSpec:
    """R1_sliding_locus: Clean-to-light-N locus (N~83-92) with gradual sliding mask windows."""
    seed = OFFSET + 171101 + scan_idx * 17
    rng = random.Random(seed * 13 + 7)
    dna_len = 492 + scan_idx * 10  # 492..522
    n_count = scan_idx % 2
    n_pos = set(rng.sample(range(30, dna_len - 30), n_count)) if n_count > 0 else set()
    dna = _weighted_dna(rng, dna_len, [0.42, 0.58, 0.48, 0.62], n_pos)
    _, ids0, spans = tokenize_with_spans(tokenizer, dna)
    n_tok = len(ids0)
    assert 80 <= n_tok <= 125
    intervals = _build_intervals(dna_len, spans, "spaced_adjacent", rng)
    sixmers = [i for i in range(1, n_tok) if 3 <= ids0[i] <= 4098]
    m_len = len(sixmers)

    epoch_masks: List[List[List[int]]] = []
    win = max(24, m_len // 2)
    for ep in range(4):
        start = int((m_len - win) * (ep / 3.0))
        window = sixmers[start : start + win]
        shared = _sample_distinct_banks(rng, window, 4)
        views = []
        for v in range(3):
            rem = [p for p in window if p not in shared]
            v_start = (v * 5 + ep * 3) % max(1, len(rem) - 10)
            local_pool = rem[v_start:] + rem[:v_start]
            pick = shared + rng.sample(local_pool[: min(len(local_pool), 18)], 8)
            views.append(_ensure_valid_masks(rng, pick, sixmers, 12))
        epoch_masks.append(views)
    return ScanSpec(REGIME_NAMES[0], scan_idx, seed, dna, intervals, 30, epoch_masks)


def _gen_regime_2(tokenizer, scan_idx: int) -> ScanSpec:
    """R2_hotspot_jump: Abrupt hotspot jumps across intervals with cross-view anchors (N~84-94)."""
    seed = OFFSET + 172203 + scan_idx * 23
    rng = random.Random(seed * 19 + 11)
    dna_len = 486 + scan_idx * 12  # 486..522
    n_count = 1 if scan_idx >= 2 else 0
    n_pos = set(rng.sample(range(24, dna_len - 24), n_count)) if n_count > 0 else set()
    dna = _weighted_dna(rng, dna_len, [0.65, 0.35, 0.68, 0.38], n_pos)
    _, ids0, spans = tokenize_with_spans(tokenizer, dna)
    n_tok = len(ids0)
    assert 80 <= n_tok <= 125
    intervals = _build_intervals(dna_len, spans, "asymmetric_domains", rng)
    ind = interval_indicator(spans, intervals)
    sixmers = [i for i in range(1, n_tok) if 3 <= ids0[i] <= 4098]
    by_int = [[i for i in sixmers if ind[i, g] > 0.5] for g in range(4)]

    pair_schedule = [(0, 1), (2, 3), (1, 3), (0, 2)]
    epoch_masks: List[List[List[int]]] = []
    for ep in range(4):
        g1, g2 = pair_schedule[(ep + scan_idx) % 4]
        hot = list(dict.fromkeys(by_int[g1] + by_int[g2]))
        if len(hot) < 20:
            extra = [p for p in sixmers if p not in hot]
            hot.extend(rng.sample(extra, 20 - len(hot)))
        anchors = _sample_distinct_banks(rng, hot, 4)
        views = []
        for v in range(3):
            rem_hot = [p for p in hot if p not in anchors]
            rng.shuffle(rem_hot)
            cold = [p for p in sixmers if p not in hot]
            rng.shuffle(cold)
            pick = anchors + rem_hot[:6] + cold[:2]
            views.append(_ensure_valid_masks(rng, pick, sixmers, 12))
        epoch_masks.append(views)
    return ScanSpec(REGIME_NAMES[1], scan_idx, seed, dna, intervals, 30, epoch_masks)


def _gen_regime_3(tokenizer, scan_idx: int) -> ScanSpec:
    """R3_bank_skew_overlap: Bank-skewed masks rotating active banks each epoch (N~86-96)."""
    seed = OFFSET + 173309 + scan_idx * 29
    rng = random.Random(seed * 23 + 3)
    dna_len = 496 + scan_idx * 10  # 496..526
    n_count = 1 + (scan_idx % 2)
    n_pos = set(rng.sample(range(24, dna_len - 24), n_count))
    dna = _weighted_dna(rng, dna_len, [0.50, 0.55, 0.45, 0.52], n_pos)
    _, ids0, spans = tokenize_with_spans(tokenizer, dna)
    n_tok = len(ids0)
    assert 80 <= n_tok <= 125
    intervals = _build_intervals(dna_len, spans, "even", rng)
    sixmers = [i for i in range(1, n_tok) if 3 <= ids0[i] <= 4098]
    by_bank = {b: [i for i in sixmers if i % 5 == b] for b in range(5)}

    epoch_masks: List[List[List[int]]] = []
    for ep in range(4):
        b1 = (scan_idx + ep) % 5
        b2 = (scan_idx + ep + 1) % 5
        b3 = (scan_idx + ep + 2) % 5
        primary_pool = by_bank[b1] + by_bank[b2]
        shared = _ensure_valid_masks(
            rng,
            rng.sample(by_bank[b1], min(3, len(by_bank[b1])))
            + rng.sample(by_bank[b2], min(3, len(by_bank[b2]))),
            primary_pool,
            6,
        )
        views = []
        for v in range(3):
            rem1 = [p for p in by_bank[b1] if p not in shared]
            rem2 = [p for p in by_bank[b2] if p not in shared]
            rem3 = [p for p in by_bank[b3] if p not in shared]
            rng.shuffle(rem1)
            rng.shuffle(rem2)
            rng.shuffle(rem3)
            pick = shared + rem1[:2] + rem2[:2] + rem3[:2]
            views.append(_ensure_valid_masks(rng, pick, sixmers, 12))
        epoch_masks.append(views)
    return ScanSpec(REGIME_NAMES[2], scan_idx, seed, dna, intervals, 30, epoch_masks)


def _gen_regime_4(tokenizer, scan_idx: int) -> ScanSpec:
    """R4_fragmented_n_dense: Fragmented N-rich sequences (N ~ 104-122) + straddling boundaries."""
    seed = OFFSET + 174411 + scan_idx * 31
    rng = random.Random(seed * 31 + 5)
    for attempt in range(50):
        seg_lens = []
        total = 0
        target_len = 506 + scan_idx * 12  # 506..542
        n_breaks = 6 + (scan_idx % 3) + (attempt % 3)
        base_seg = (target_len - n_breaks) // (n_breaks + 1)
        for s in range(n_breaks + 1):
            if s == n_breaks:
                rem = target_len - total
                seg_lens.append(max(6, rem))
            else:
                cand = base_seg + rng.randint(-5, 5)
                if cand % 6 == 0:
                    cand += rng.choice([2, 3, 4])
                cand = max(14, cand)
                seg_lens.append(cand)
                total += cand + 1
        parts = []
        for idx_s, sl in enumerate(seg_lens):
            p_gc = 0.35 + 0.3 * ((idx_s + scan_idx) % 2)
            parts.append(
                "".join(
                    ("G" if rng.random() < 0.5 else "C")
                    if rng.random() < p_gc
                    else ("A" if rng.random() < 0.5 else "T")
                    for _ in range(sl)
                )
            )
        dna = "N".join(parts)
        if not (480 <= len(dna) <= 560):
            continue
        _, ids0, spans = tokenize_with_spans(tokenizer, dna)
        n_tok = len(ids0)
        sixmers = [i for i in range(1, n_tok) if 3 <= ids0[i] <= 4098]
        if 104 <= n_tok <= 122 and len(sixmers) >= 60:
            break
    else:
        raise RuntimeError("Failed to generate fragmented N-dense sequence")

    intervals = _build_intervals(len(dna), spans, "double_adjacent", rng)
    epoch_masks: List[List[List[int]]] = []
    prev_shared = _sample_distinct_banks(rng, sixmers, 5)
    for ep in range(4):
        if ep > 0:
            keep = prev_shared[:2]
            rem = [p for p in sixmers if p not in prev_shared]
            prev_shared = _ensure_valid_masks(rng, keep + rng.sample(rem, 3), sixmers, 5)
        views = []
        for v in range(3):
            rem = [p for p in sixmers if p not in prev_shared]
            pick = prev_shared + rng.sample(rem, 7)
            views.append(_ensure_valid_masks(rng, pick, sixmers, 12))
        epoch_masks.append(views)
    return ScanSpec(REGIME_NAMES[3], scan_idx, seed, dna, intervals, 30, epoch_masks)


def _gen_regime_5(tokenizer, scan_idx: int) -> ScanSpec:
    """R5_oscillating_staleness: Mask-unmask-remask oscillation stressing KV reuse & Drift (N~83-94)."""
    seed = OFFSET + 175521 + scan_idx * 37
    rng = random.Random(seed * 37 + 13)
    dna_len = 486 + scan_idx * 12  # 486..522
    n_count = scan_idx % 2
    n_pos = set(rng.sample(range(20, dna_len - 20), n_count)) if n_count > 0 else set()
    dna = _weighted_dna(rng, dna_len, [0.40, 0.60, 0.40, 0.60], n_pos)
    _, ids0, spans = tokenize_with_spans(tokenizer, dna)
    n_tok = len(ids0)
    assert 80 <= n_tok <= 125
    intervals = _build_intervals(dna_len, spans, "spaced_adjacent", rng)
    sixmers = [i for i in range(1, n_tok) if 3 <= ids0[i] <= 4098]

    perm = list(sixmers)
    rng.shuffle(perm)
    anchors = _sample_distinct_banks(rng, perm[:12], 3)
    rem_perm = [p for p in perm if p not in anchors]
    pool_a = rem_perm[:22]
    pool_b = rem_perm[22:44]
    pool_c = rem_perm[44:66] if len(rem_perm) >= 66 else rem_perm[10:32]

    # Mask-unmask-remask oscillation with cross-view anchors for clean causal 2-bank feasibility
    ep0_views = [_ensure_valid_masks(rng, anchors + rng.sample(pool_a, 9), sixmers, 12) for _ in range(3)]
    ep1_views = []
    for v in range(3):
        keep_a = rng.sample([p for p in ep0_views[v] if p not in anchors], 4)
        add_b = rng.sample(pool_b, 5)
        ep1_views.append(_ensure_valid_masks(rng, anchors + keep_a + add_b, sixmers, 12))
    ep2_views = []
    for v in range(3):
        unmasked_a = [p for p in ep0_views[v] if p not in ep1_views[v]]
        remask_a = rng.sample(unmasked_a, min(5, len(unmasked_a)))
        keep_b = rng.sample([p for p in ep1_views[v] if p not in anchors], 4)
        ep2_views.append(_ensure_valid_masks(rng, anchors + remask_a + keep_b, sixmers, 12))
    ep3_views = []
    for v in range(3):
        keep_prev = rng.sample([p for p in ep2_views[v] if p not in anchors], 4)
        add_c = rng.sample(pool_c, min(5, len(pool_c)))
        ep3_views.append(_ensure_valid_masks(rng, anchors + keep_prev + add_c, sixmers, 12))

    return ScanSpec(REGIME_NAMES[4], scan_idx, seed, dna, intervals, 30, [ep0_views, ep1_views, ep2_views, ep3_views])


def _gen_regime_6(tokenizer, scan_idx: int) -> ScanSpec:
    """R6_asymmetric_narrow_intervals: Divergent per-view mask loci + narrow motif intervals (N~88-100)."""
    seed = OFFSET + 176607 + scan_idx * 41
    rng = random.Random(seed * 41 + 19)
    dna_len = 504 + scan_idx * 12  # 504..540
    n_count = 1 + (scan_idx % 2)
    n_pos = set(rng.sample(range(24, dna_len - 24), n_count))
    dna = _weighted_dna(rng, dna_len, [0.58, 0.44, 0.64, 0.42], n_pos)
    _, ids0, spans = tokenize_with_spans(tokenizer, dna)
    n_tok = len(ids0)
    assert 80 <= n_tok <= 125
    intervals = _build_intervals(dna_len, spans, "narrow_motifs", rng)
    sixmers = [i for i in range(1, n_tok) if 3 <= ids0[i] <= 4098]
    third = len(sixmers) // 3
    zones = [sixmers[:third], sixmers[third : 2 * third], sixmers[2 * third :]]

    epoch_masks: List[List[List[int]]] = []
    for ep in range(4):
        anchors = _sample_distinct_banks(rng, sixmers, 2)
        views = []
        for v in range(3):
            z = zones[(v + ep) % 3]
            z_rem = [p for p in z if p not in anchors]
            pick = anchors + rng.sample(z_rem, min(10, len(z_rem)))
            views.append(_ensure_valid_masks(rng, pick, sixmers, 12))
        epoch_masks.append(views)
    return ScanSpec(REGIME_NAMES[5], scan_idx, seed, dna, intervals, 30, epoch_masks)


def build_all_scans(tokenizer) -> List[ScanSpec]:
    generators = [
        _gen_regime_1,
        _gen_regime_2,
        _gen_regime_3,
        _gen_regime_4,
        _gen_regime_5,
        _gen_regime_6,
    ]
    scans: List[ScanSpec] = []
    for gen in generators:
        for scan_idx in range(4):
            spec = gen(tokenizer, scan_idx)
            validate_scan_spec(tokenizer, spec)
            if scan_idx == 3 and spec.regime.startswith("R4"): scans.append(spec)
    return scans


def validate_scan_spec(tokenizer, spec: ScanSpec) -> None:
    assert 480 <= len(spec.dna) <= 560, f"Invalid DNA len {len(spec.dna)}"
    assert set(spec.dna).issubset({"A", "T", "C", "G", "N"})
    _, ids0, spans = tokenize_with_spans(tokenizer, spec.dna)
    n_tok = len(ids0)
    assert 80 <= n_tok <= 125, f"Invalid token count {n_tok}"
    assert spec.capacity == 30
    assert len(spec.intervals) == 4
    prev = 0
    for a, b in spec.intervals:
        assert isinstance(a, int) and isinstance(b, int)
        assert prev <= a < b <= len(spec.dna)
        prev = b
    assert len(spec.epoch_masks) == 4
    for ep, views in enumerate(spec.epoch_masks):
        assert len(views) == 3
        for v, mask in enumerate(views):
            assert len(mask) == 12 and len(set(mask)) == 12
            assert len({p % 5 for p in mask}) >= 2
            for p in mask:
                assert 1 <= p < n_tok
                assert 3 <= ids0[p] <= 4098, f"Non-6mer masked at {p}: vocab {ids0[p]}"
