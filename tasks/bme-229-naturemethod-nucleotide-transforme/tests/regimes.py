"""Independent hidden workload generator for rolling DNA attention cache verification."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch

from tokenizers import KmersTokenizer


BASES = ("A", "T", "C", "G")

SMOKE_DNA = "ACCGTANATGCCGTATATTG" * 4
SMOKE_SEED = 1
SMOKE_MASKS = [[1], [3], [4]]
SMOKE_INTERVALS = [(1, 5), (22, 27), (40, 44), (66, 72)]
SMOKE_CAPACITY = 6


@dataclass(frozen=True)
class ScanSpec:
    regime: str
    scan_idx: int
    seed: int
    dna: str
    intact_tokens: Tuple[int, ...]
    intervals: Tuple[Tuple[int, int], ...]
    capacity: int
    # epochs[e] -> tuple of 3 sorted tuples of 12 masked token positions (for views 1, 2, 3)
    epoch_masks: Tuple[Tuple[Tuple[int, ...], ...], ...]


def token_spans(dna: str) -> Tuple[List[str], List[int], List[Tuple[int, int]]]:
    tok_strs, tok_ids = KmersTokenizer().tokenize(dna)
    spans: List[Tuple[int, int]] = [(0, 0)]  # <cls> has no bases
    cursor = 0
    for s in tok_strs[1:]:
        spans.append((cursor, cursor + len(s)))
        cursor += len(s)
    if cursor != len(dna):
        raise ValueError(f"Span reconstruction mismatch: {cursor} != {len(dna)}")
    return tok_strs, tok_ids, spans


def interval_membership(dna: str, intervals: Sequence[Tuple[int, int]]) -> torch.Tensor:
    _, tok_ids, spans = token_spans(dna)
    n_tok = len(tok_ids)
    f_mat = torch.zeros((n_tok, 4), dtype=torch.float64)
    for i in range(1, n_tok):
        s_i, e_i = spans[i]
        for c, (a_c, b_c) in enumerate(intervals):
            if min(e_i, b_c) > max(s_i, a_c):
                f_mat[i, c] = 1.0
    return f_mat


def _make_dna(
    rng: random.Random,
    length: int,
    n_positions: Sequence[int],
    gc_profile: Sequence[float] | None = None,
) -> str:
    n_set = set(n_positions)
    chars: List[str] = []
    for idx in range(length):
        if idx in n_set:
            chars.append("N")
        else:
            if gc_profile is None:
                chars.append(rng.choice(BASES))
            else:
                block = min(len(gc_profile) - 1, idx * len(gc_profile) // length)
                p_gc = gc_profile[block]
                if rng.random() < p_gc:
                    chars.append("G" if rng.random() < 0.5 else "C")
                else:
                    chars.append("A" if rng.random() < 0.5 else "T")
    return "".join(chars)


def _sixmer_positions(tok_ids: Sequence[int]) -> List[int]:
    return [i for i, tid in enumerate(tok_ids) if 3 <= tid <= 4098]


def _pick_unique(rng: random.Random, pool: Sequence[int], k: int, exclude: set[int]) -> List[int]:
    avail = [p for p in pool if p not in exclude]
    if len(avail) < k:
        raise RuntimeError(f"Insufficient pool: need {k}, have {len(avail)}")
    return rng.sample(avail, k)


def _validate_scan(spec: ScanSpec) -> None:
    dna = spec.dna
    assert 480 <= len(dna) <= 560, f"dna length {len(dna)} out of [480, 560]"
    assert set(dna).issubset({"A", "T", "C", "G", "N"})
    tok_strs, tok_ids, spans = token_spans(dna)
    n_tok = len(tok_ids)
    assert tuple(tok_ids) == spec.intact_tokens
    assert 80 <= n_tok <= 125, f"N={n_tok} out of [80, 125]"
    assert spec.capacity == 30
    assert len(spec.intervals) == 4
    prev_b = 0
    for a, b in spec.intervals:
        assert prev_b <= a < b <= len(dna), f"invalid intervals {spec.intervals}"
        prev_b = b
    f_mat = interval_membership(dna, spec.intervals)
    for c in range(4):
        cov = int(f_mat[:, c].sum().item())
        assert cov >= 4, f"interval {c} covers only {cov} tokens"
    assert len(spec.epoch_masks) == 4
    for e, views in enumerate(spec.epoch_masks):
        assert len(views) == 3
        for v, m in enumerate(views):
            assert len(m) == 12
            assert len(set(m)) == 12
            for pos in m:
                assert 3 <= tok_ids[pos] <= 4098, f"non-6mer masked at pos {pos}"
            banks = {pos % 5 for pos in m}
            assert len(banks) >= 2, f"epoch {e} view {v} spans < 2 banks: {banks}"


def _build_regime_1_steady_turnover(rng: random.Random, scan_idx: int) -> ScanSpec:
    """Balanced locus, well-spaced intervals, ~50% mask turnover per epoch."""
    length = rng.randint(504, 540)
    n_cnt = rng.randint(2, 5)
    n_pos = sorted(rng.sample(range(18, length - 18), n_cnt))
    dna = _make_dna(rng, length, n_pos)
    _, tok_ids, _ = token_spans(dna)
    sixmers = _sixmer_positions(tok_ids)

    # 4 balanced annotated intervals (~42-66 bp each, ~42% locus coverage)
    seg = length // 4
    intervals = []
    for c in range(4):
        width = rng.randint(42, 66)
        start_lo = c * seg + 10
        start_hi = max(start_lo, (c + 1) * seg - width - 10)
        a = rng.randint(start_lo, start_hi)
        b = min(a + width, length - 2)
        intervals.append((a, b))

    # Build 4 epochs with ~50% turnover and 4 shared masks across views
    by_bank = {b: [p for p in sixmers if p % 5 == b] for b in range(5)}
    epoch_masks = []
    prev_views: List[List[int]] | None = None
    for e in range(4):
        # 4 shared masks across 4 distinct banks
        shared_banks = [(e + k) % 5 for k in range(4)]
        shared = []
        used = set()
        for b in shared_banks:
            p = rng.choice([x for x in by_bank[b] if x not in used])
            shared.append(p)
            used.add(p)
        views = []
        for v in range(3):
            cur = list(shared)
            cur_set = set(cur)
            if prev_views is not None:
                carry = [p for p in prev_views[v] if p not in cur_set]
                rng.shuffle(carry)
                keep = carry[:5]
                cur.extend(keep)
                cur_set.update(keep)
            need = 12 - len(cur)
            extra = _pick_unique(rng, sixmers, need, cur_set)
            cur.extend(extra)
            views.append(tuple(sorted(cur)))
        prev_views = [list(vw) for vw in views]
        epoch_masks.append(tuple(views))

    spec = ScanSpec(
        regime="regime_1_steady_turnover",
        scan_idx=scan_idx,
        seed=229100 + scan_idx,
        dna=dna,
        intact_tokens=tuple(tok_ids),
        intervals=tuple(intervals),
        capacity=30,
        epoch_masks=tuple(epoch_masks),
    )
    _validate_scan(spec)
    return spec


def _build_regime_2_n_fragmented_boundaries(rng: random.Random, scan_idx: int) -> ScanSpec:
    """High-N fragmented tokenization (N near 105-122) + boundary-touching & straddling intervals."""
    for _ in range(50):
        length = rng.randint(512, 558)
        n_cnt = rng.randint(9, 13)
        # Place Ns at non-6-aligned offsets to create 1-mer leftovers & push N up
        n_pos = []
        step = (length - 30) // n_cnt
        for k in range(n_cnt):
            base_p = 15 + k * step + rng.randint(1, max(2, step - 4))
            if base_p < length - 8 and base_p not in n_pos:
                n_pos.append(base_p)
        dna = _make_dna(rng, length, n_pos)
        _, tok_ids, spans = token_spans(dna)
        n_tok = len(tok_ids)
        sixmers = _sixmer_positions(tok_ids)
        if 104 <= n_tok <= 123 and len(sixmers) >= 60:
            break
    else:
        raise RuntimeError("Failed to synthesize regime 2 DNA")

    # Place intervals so interval 0 & 1 share an exact cut INSIDE a 6-mer (straddling!)
    # and interval 2 & 3 share an exact token boundary (touching -> 0 overlap on boundary touch!)
    mid_sixmers_1 = [p for p in sixmers if spans[p][0] > 90 and spans[p][1] < 220]
    straddle_tok = mid_sixmers_1[len(mid_sixmers_1) // 2]
    cut_inside = spans[straddle_tok][0] + 3  # cuts right through middle of a 6-mer!

    mid_sixmers_2 = [p for p in sixmers if spans[p][0] > 320 and spans[p][1] < length - 70]
    touch_tok = mid_sixmers_2[len(mid_sixmers_2) // 2]
    cut_boundary = spans[touch_tok][0]  # exact token boundary touch!

    intervals = (
        (max(12, cut_inside - 54), cut_inside),
        (cut_inside, min(cut_boundary - 36, cut_inside + 52)),
        (max(cut_inside + 60, cut_boundary - 52), cut_boundary),
        (cut_boundary, min(length - 8, cut_boundary + 54)),
    )

    by_bank = {b: [p for p in sixmers if p % 5 == b] for b in range(5)}
    # Identify 6-mers near N tokens or straddling intervals
    near_n = [
        p
        for p in sixmers
        if (p - 1 >= 1 and tok_ids[p - 1] == 4103)
        or (p + 1 < n_tok and tok_ids[p + 1] == 4103)
        or any(min(spans[p][1], b) > max(spans[p][0], a) for a, b in intervals)
    ]

    epoch_masks = []
    for e in range(4):
        shared_banks = [(e + k) % 5 for k in range(3)]
        shared = []
        for b in shared_banks:
            cand = [p for p in by_bank[b] if p in near_n] or by_bank[b]
            shared.append(rng.choice(cand))
        views = []
        for v in range(3):
            cur = list(shared)
            cur_set = set(cur)
            near_avail = [p for p in near_n if p not in cur_set]
            take_n = min(5, len(near_avail))
            if take_n > 0:
                picked = rng.sample(near_avail, take_n)
                cur.extend(picked)
                cur_set.update(picked)
            cur.extend(_pick_unique(rng, sixmers, 12 - len(cur), cur_set))
            views.append(tuple(sorted(cur)))
        epoch_masks.append(tuple(views))

    spec = ScanSpec(
        regime="regime_2_n_fragmented_boundaries",
        scan_idx=scan_idx,
        seed=229200 + scan_idx,
        dna=dna,
        intact_tokens=tuple(tok_ids),
        intervals=intervals,
        capacity=30,
        epoch_masks=tuple(epoch_masks),
    )
    _validate_scan(spec)
    return spec


def _build_regime_3_bank_rotating_skew(rng: random.Random, scan_idx: int) -> ScanSpec:
    """Adversarial bank-skewed mask migration rotating across banks every epoch."""
    length = rng.randint(492, 534)
    n_cnt = rng.randint(1, 3)
    n_pos = sorted(rng.sample(range(24, length - 24), n_cnt))
    dna = _make_dna(rng, length, n_pos)
    _, tok_ids, _ = token_spans(dna)
    sixmers = _sixmer_positions(tok_ids)
    by_bank = {b: [p for p in sixmers if p % 5 == b] for b in range(5)}

    seg = length // 4
    intervals = tuple(
        (c * seg + 28, min(c * seg + 28 + rng.randint(44, 62), (c + 1) * seg - 12))
        for c in range(4)
    )

    epoch_masks = []
    for e in range(4):
        # Rotating heavy pair of banks for this epoch
        b_primary = (2 * e + scan_idx) % 5
        b_secondary = (b_primary + 1) % 5
        b_tertiary = (b_primary + 2) % 5

        # Shared core across views: 2 in b_primary, 2 in b_secondary
        # Guarantees 1-admission-per-bank feasibility even under tight locks!
        shared_p = rng.sample(by_bank[b_primary], 2)
        shared_s = rng.sample(by_bank[b_secondary], 2)
        shared = shared_p + shared_s

        views = []
        for v in range(3):
            cur = list(shared)
            cur_set = set(cur)
            # Heavily skew 6 more masks into b_primary (total 8 in primary)
            # and 2 into secondary/tertiary
            avail_p = [p for p in by_bank[b_primary] if p not in cur_set]
            take_p = min(6, len(avail_p))
            pick_p = rng.sample(avail_p, take_p)
            cur.extend(pick_p)
            cur_set.update(pick_p)

            alt_bank = b_secondary if v != 2 else b_tertiary
            avail_alt = [p for p in by_bank[alt_bank] if p not in cur_set]
            need = 12 - len(cur)
            if len(avail_alt) >= need:
                pick_alt = rng.sample(avail_alt, need)
            else:
                pick_alt = avail_alt + _pick_unique(
                    rng, sixmers, need - len(avail_alt), cur_set | set(avail_alt)
                )
            cur.extend(pick_alt)
            views.append(tuple(sorted(cur)))
        epoch_masks.append(tuple(views))

    spec = ScanSpec(
        regime="regime_3_bank_rotating_skew",
        scan_idx=scan_idx,
        seed=229300 + scan_idx,
        dna=dna,
        intact_tokens=tuple(tok_ids),
        intervals=intervals,
        capacity=30,
        epoch_masks=tuple(epoch_masks),
    )
    _validate_scan(spec)
    return spec


def _build_regime_4_disjoint_churn_drift(rng: random.Random, scan_idx: int) -> ScanSpec:
    """Near-complete epoch-to-epoch mask churn and low cross-view overlap."""
    length = rng.randint(504, 546)
    n_cnt = rng.randint(3, 6)
    n_pos = sorted(rng.sample(range(16, length - 16), n_cnt))
    dna = _make_dna(rng, length, n_pos)
    _, tok_ids, _ = token_spans(dna)
    sixmers = _sixmer_positions(tok_ids)
    by_bank = {b: [p for p in sixmers if p % 5 == b] for b in range(5)}

    intervals = (
        (24, 78),
        (150, 204),
        (276, 336),
        (402, min(length - 18, 462)),
    )

    epoch_masks = []
    prev_all: set[int] = set()
    prev_views: List[List[int]] | None = None
    for e in range(4):
        # 4 shared masks across 4 distinct banks (fresh each epoch -> high churn!)
        shared_banks = [(e * 2 + k) % 5 for k in range(4)]
        shared = []
        used_epoch: set[int] = set()
        for b in shared_banks:
            fresh = [p for p in by_bank[b] if p not in prev_all and p not in used_epoch]
            pool = fresh if fresh else [p for p in by_bank[b] if p not in used_epoch]
            p = rng.choice(pool)
            shared.append(p)
            used_epoch.add(p)

        # Remaining 8 masks per view: keep 2 from previous epoch, replace 6 with fresh disjoint masks (~75-83% churn)
        views = []
        for v in range(3):
            cur = list(shared)
            cur_set = set(cur)
            if prev_views is not None:
                carry = [p for p in prev_views[v] if p not in cur_set]
                rng.shuffle(carry)
                keep = carry[:2]
                cur.extend(keep)
                cur_set.update(keep)
            need = 12 - len(cur)
            fresh_disjoint = [
                p for p in sixmers if p not in prev_all and p not in used_epoch and p not in cur_set
            ]
            take = min(need, len(fresh_disjoint))
            picked = rng.sample(fresh_disjoint, take)
            cur.extend(picked)
            cur_set.update(picked)
            used_epoch.update(picked)
            if len(cur) < 12:
                fallback = [p for p in sixmers if p not in cur_set and p not in prev_all]
                if len(fallback) < 12 - len(cur):
                    fallback = [p for p in sixmers if p not in cur_set]
                extra = rng.sample(fallback, 12 - len(cur))
                cur.extend(extra)
                used_epoch.update(extra)
            views.append(tuple(sorted(cur)))
        prev_views = [list(vw) for vw in views]
        prev_all = set(used_epoch)
        epoch_masks.append(tuple(views))

    spec = ScanSpec(
        regime="regime_4_disjoint_churn_drift",
        scan_idx=scan_idx,
        seed=229400 + scan_idx,
        dna=dna,
        intact_tokens=tuple(tok_ids),
        intervals=intervals,
        capacity=30,
        epoch_masks=tuple(epoch_masks),
    )
    _validate_scan(spec)
    return spec


def _build_regime_5_hotspot_flip_reentry(rng: random.Random, scan_idx: int) -> ScanSpec:
    """Correlated multi-view interval hotspots jumping and flipping back at epoch 3."""
    length = rng.randint(486, 540)
    n_cnt = rng.randint(2, 5)
    n_pos = sorted(rng.sample(range(20, length - 20), n_cnt))
    dna = _make_dna(rng, length, n_pos)
    _, tok_ids, spans = token_spans(dna)
    sixmers = _sixmer_positions(tok_ids)

    # 2 compact intervals (0, 1) + 2 moderate intervals (2, 3) (~44% coverage)
    intervals = (
        (24, 66),
        (114, 156),
        (216, 288),
        (360, min(length - 12, 432)),
    )
    f_mat = interval_membership(dna, intervals)
    in_01 = [p for p in sixmers if f_mat[p, 0].item() > 0 or f_mat[p, 1].item() > 0]
    in_23 = [p for p in sixmers if f_mat[p, 2].item() > 0 or f_mat[p, 3].item() > 0]
    outside = [p for p in sixmers if f_mat[p].sum().item() == 0]

    # Epoch 0: hotspot in intervals 0&1; Epoch 1: jump to 2&3;
    # Epoch 2: outside intervals; Epoch 3: flip back to intervals 0&1!
    epoch_pools = [in_01, in_23, outside, in_01]
    epoch_masks = []
    for e in range(4):
        pool = epoch_pools[e]
        # 8 shared hotspot masks spanning >= 2 banks
        if len(pool) >= 8:
            shared = rng.sample(pool, 8)
        else:
            shared = list(pool) + _pick_unique(rng, sixmers, 8 - len(pool), set(pool))
        # Ensure shared spans >= 2 banks
        if len({p % 5 for p in shared}) < 2:
            alt = [p for p in sixmers if p % 5 != shared[0] % 5 and p not in shared]
            shared[-1] = rng.choice(alt)
        views = []
        for v in range(3):
            cur = list(shared)
            cur_set = set(cur)
            rem_pool = [p for p in pool if p not in cur_set]
            if len(rem_pool) >= 4:
                cur.extend(rng.sample(rem_pool, 4))
            else:
                cur.extend(rem_pool)
                cur_set.update(rem_pool)
                cur.extend(_pick_unique(rng, sixmers, 12 - len(cur), cur_set))
            views.append(tuple(sorted(cur)))
        epoch_masks.append(tuple(views))

    spec = ScanSpec(
        regime="regime_5_hotspot_flip_reentry",
        scan_idx=scan_idx,
        seed=229500 + scan_idx,
        dna=dna,
        intact_tokens=tuple(tok_ids),
        intervals=intervals,
        capacity=30,
        epoch_masks=tuple(epoch_masks),
    )
    _validate_scan(spec)
    return spec


def _build_regime_6_gc_skew_high_compression(rng: random.Random, scan_idx: int) -> ScanSpec:
    """Long GC/AT-domain skewed locus (N ~ 98-112), 1 compact + 3 moderate intervals, mixed view churn."""
    for _ in range(50):
        length = rng.randint(528, 556)
        n_cnt = rng.randint(4, 7)
        n_pos = sorted(rng.sample(range(14, length - 14), n_cnt))
        gc_profile = [0.68, 0.32, 0.70, 0.30, 0.66] if scan_idx % 2 == 0 else [0.32, 0.70, 0.30, 0.68, 0.34]
        dna = _make_dna(rng, length, n_pos, gc_profile=gc_profile)
        _, tok_ids, _ = token_spans(dna)
        n_tok = len(tok_ids)
        sixmers = _sixmer_positions(tok_ids)
        if 96 <= n_tok <= 112 and len(sixmers) >= 65:
            break
    else:
        raise RuntimeError("Failed to synthesize regime 6 DNA")

    # 1 compact motif interval (38 bp) + 3 varied moderate intervals (~40% total coverage)
    intervals = (
        (18, 56),
        (108, 168),
        (252, 318),
        (414, min(length - 12, 480)),
    )
    by_bank = {b: [p for p in sixmers if p % 5 == b] for b in range(5)}

    epoch_masks = []
    prev_v1: List[int] = []
    prev_v2: List[int] = []
    for e in range(4):
        # 3 shared masks across 3 distinct banks
        shared_banks = [(e + k) % 5 for k in range(3)]
        shared = [rng.choice(by_bank[b]) for b in shared_banks]

        # View 1: full churn avoiding previous view 1 masks
        v1 = list(shared)
        s1 = set(v1)
        pool1 = [p for p in sixmers if p not in s1 and p not in prev_v1]
        v1.extend(rng.sample(pool1, 12 - len(v1)))

        # View 2: 50% turnover
        v2 = list(shared)
        s2 = set(v2)
        if prev_v2:
            keep = [p for p in prev_v2 if p not in s2]
            rng.shuffle(keep)
            v2.extend(keep[:4])
            s2.update(keep[:4])
        v2.extend(_pick_unique(rng, sixmers, 12 - len(v2), s2))

        # View 3: bank-concentrated into two rotating banks
        v3 = list(shared)
        s3 = set(v3)
        b_a = (e + 1) % 5
        b_b = (e + 3) % 5
        pool3 = [p for p in by_bank[b_a] + by_bank[b_b] if p not in s3]
        take3 = min(12 - len(v3), len(pool3))
        v3.extend(rng.sample(pool3, take3))
        s3.update(v3)
        if len(v3) < 12:
            v3.extend(_pick_unique(rng, sixmers, 12 - len(v3), s3))

        prev_v1 = list(v1)
        prev_v2 = list(v2)
        epoch_masks.append((tuple(sorted(v1)), tuple(sorted(v2)), tuple(sorted(v3))))

    spec = ScanSpec(
        regime="regime_6_gc_skew_high_compression",
        scan_idx=scan_idx,
        seed=229600 + scan_idx,
        dna=dna,
        intact_tokens=tuple(tok_ids),
        intervals=intervals,
        capacity=30,
        epoch_masks=tuple(epoch_masks),
    )
    _validate_scan(spec)
    return spec


REGIME_BUILDERS = [
    ("regime_1_steady_turnover", _build_regime_1_steady_turnover),
    ("regime_2_n_fragmented_boundaries", _build_regime_2_n_fragmented_boundaries),
    ("regime_3_bank_rotating_skew", _build_regime_3_bank_rotating_skew),
    ("regime_4_disjoint_churn_drift", _build_regime_4_disjoint_churn_drift),
    ("regime_5_hotspot_flip_reentry", _build_regime_5_hotspot_flip_reentry),
    ("regime_6_gc_skew_high_compression", _build_regime_6_gc_skew_high_compression),
]


def build_all_scans() -> List[ScanSpec]:
    scans: List[ScanSpec] = []
    for r_idx, (_, builder) in enumerate(REGIME_BUILDERS):
        for s_idx in range(4):
            rng = random.Random(2290001 + r_idx * 1009 + s_idx * 97)
            scans.append(builder(rng, s_idx))
    return scans
