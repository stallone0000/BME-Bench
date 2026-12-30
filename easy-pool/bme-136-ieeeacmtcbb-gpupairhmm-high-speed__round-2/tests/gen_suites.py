#!/usr/bin/env python3
"""Deterministic hidden workload generator for streaming multi-tile Pair-HMM verification."""

import argparse
import json
import random
from pathlib import Path

BASES = "ACGT"
BASES_N = "ACGTN"


def rand_dna(rng: random.Random, length: int, n_prob: float = 0.0) -> str:
    if n_prob <= 0.0:
        return "".join(rng.choice(BASES) for _ in range(length))
    out = []
    for _ in range(length):
        if rng.random() < n_prob:
            out.append("N")
        else:
            out.append(rng.choice(BASES))
    return "".join(out)


def rand_qual(rng: random.Random, length: int, lo: int, hi: int) -> str:
    return "".join(chr(33 + rng.randint(lo, hi)) for _ in range(length))


def make_read(rng: random.Random, m: int, profile: str = "normal") -> tuple[str, str, str, str, str]:
    if profile == "underflow":
        seq = rand_dna(rng, m, n_prob=0.0)
        q = rand_qual(rng, m, 38, 42)
        ins = rand_qual(rng, m, 38, 44)
        dl = rand_qual(rng, m, 38, 44)
        gap = rand_qual(rng, m, 12, 16)
    elif profile == "high_error_n":
        seq = rand_dna(rng, m, n_prob=0.12)
        q = rand_qual(rng, m, 4, 14)
        ins = rand_qual(rng, m, 5, 16)
        dl = rand_qual(rng, m, 5, 16)
        gap = rand_qual(rng, m, 1, 8)
    elif profile == "homopolymer":
        ch = rng.choice(["A", "C", "G", "T", "N"])
        seq = "".join(ch if rng.random() < 0.8 else rng.choice(BASES_N) for _ in range(m))
        q = rand_qual(rng, m, 10, 35)
        ins = rand_qual(rng, m, 8, 22)
        dl = rand_qual(rng, m, 8, 22)
        gap = rand_qual(rng, m, 1, 6)
    elif profile == "extreme_bounds":
        seq = rand_dna(rng, m, n_prob=0.08)
        q = "".join(chr(33 + rng.choice([4, 5, 20, 41, 42])) for _ in range(m))
        ins = "".join(chr(33 + rng.choice([5, 6, 25, 43, 44])) for _ in range(m))
        dl = "".join(chr(33 + rng.choice([5, 6, 25, 43, 44])) for _ in range(m))
        gap = "".join(chr(33 + rng.choice([1, 2, 8, 15, 16])) for _ in range(m))
    else:
        seq = rand_dna(rng, m, n_prob=0.02)
        q = rand_qual(rng, m, 15, 38)
        ins = rand_qual(rng, m, 18, 40)
        dl = rand_qual(rng, m, 18, 40)
        gap = rand_qual(rng, m, 4, 13)
    return seq, q, ins, dl, gap


def write_stream(fh, K_cap: int, reads: list[tuple[str, str, str, str, str]], epochs: list[list[str]]):
    fh.write(f"{len(reads)} {len(epochs)} {K_cap}\n")
    for rd in reads:
        fh.write(" ".join(rd) + "\n")
    for panel in epochs:
        fh.write(f"{len(panel)}\n")
        for h in panel:
            fh.write(h + "\n")


def gen_distinct_strings(rng: random.Random, count: int, length: int, n_prob: float = 0.0,
                         distinct_first: bool = False, distinct_last: bool = False) -> list[str]:
    seen = set()
    out = []
    idx = 0
    while len(out) < count:
        s = list(rand_dna(rng, length, n_prob=n_prob))
        if distinct_first and length >= 1:
            s[0] = BASES[idx % 4]
        if distinct_last and length >= 1:
            s[-1] = BASES[idx % 4]
        st = "".join(s)
        if st not in seen:
            seen.add(st)
            out.append(st)
            idx += 1
    return out


def build_active_region_stream(
    rng: random.Random,
    *,
    read_lens: list[int],
    read_profile: str,
    E: int,
    K_cap: int,
    H: int,
    B_L: int,
    B_R: int,
    d_L: int,
    d_R: int,
    v_L: int,
    v_R: int,
    Lf: int,
    Rf: int,
    n_prob: float = 0.0,
    jitter: int = 0,
    dup_count: int = 0,
    underflow_mismatch: bool = False,
) -> tuple[int, list[tuple[str, str, str, str, str]], list[list[str]]]:
    """Generate a realistic streaming active-region variant-calling haplotype panel.

    Structure:
      - B_L conserved left flanking anchors A_L[0..B_L-1] (len d_L)
      - B_R conserved right flanking anchors A_R[0..B_R-1] (len d_R)
      - Each epoch introduces evolving phased active-core alleles:
          * Lf distinct left halves: A_L[b] + V_L (len d_L + v_L [+ jitter])
          * Rf distinct right halves: V_R + A_R[b] (len v_R [+ jitter] + d_R)
      - Distinct branches leaving any A_L / entering any A_R cycle their boundary base
        over A,C,G,T so prefix/suffix trie branch depths are cleanly defined at d_L and d_R
        and at the combinatorial seam d_L + v_L.
      - Epoch 0 includes one left-deletion allele (A_L[b] + V_R + A_R) per A_L and one
        right-deletion allele (A_L + V_L + A_R[b]) per A_R, reflecting natural active-region
        indel alleles alongside full-length recombinant haplotypes.
    """
    reads = [make_read(rng, m, read_profile) for m in read_lens]
    if underflow_mismatch:
        # Force reads to be predominantly 'A' and haplotypes predominantly 'C','G','T'
        reads = [
            ("A" * m,
             rand_qual(rng, m, 39, 42),
             rand_qual(rng, m, 39, 44),
             rand_qual(rng, m, 39, 44),
             rand_qual(rng, m, 13, 16))
            for m in read_lens
        ]

    def mk_seq(length: int) -> str:
        if underflow_mismatch:
            return "".join(rng.choice("CGT") for _ in range(length))
        return rand_dna(rng, length, n_prob=n_prob)

    def gen_anchors(count: int, length: int) -> list[str]:
        seen = set()
        res = []
        while len(res) < count:
            s = mk_seq(length)
            if s not in seen:
                seen.add(s)
                res.append(s)
        return res

    A_L = gen_anchors(B_L, d_L)
    A_R = gen_anchors(B_R, d_R)
    used_left_full = set(A_L)
    used_right_full = set(A_R)

    epochs: list[list[str]] = []
    for e in range(E):
        # Partition Lf across B_L anchors, Rf across B_R anchors
        left_halves: list[tuple[int, str]] = []
        for idx in range(Lf):
            b = idx % B_L
            k_in_b = idx // B_L
            lv = v_L + (rng.choice([-jitter, 0, jitter]) if jitter > 0 else 0)
            while True:
                vseq = list(mk_seq(lv))
                # Ensure distinct leading base among branches of same A_L
                alph = "CGT" if underflow_mismatch else BASES
                vseq[0] = alph[k_in_b % len(alph)]
                vseq[-1] = alph[(idx + e) % len(alph)]
                full = A_L[b] + "".join(vseq)
                if full not in used_left_full:
                    used_left_full.add(full)
                    left_halves.append((b, full))
                    break

        right_halves: list[tuple[int, str]] = []
        for idx in range(Rf):
            b = idx % B_R
            k_in_b = idx // B_R
            rv = v_R + (rng.choice([-jitter, 0, jitter]) if jitter > 0 else 0)
            while True:
                vseq = list(mk_seq(rv))
                alph = "CGT" if underflow_mismatch else BASES
                vseq[-1] = alph[k_in_b % len(alph)]
                vseq[0] = alph[(idx + e) % len(alph)]
                full = "".join(vseq) + A_R[b]
                if full not in used_right_full:
                    used_right_full.add(full)
                    right_halves.append((b, full))
                    break

        panel: list[str] = []
        if e == 0:
            # Include natural left-deletion (A_L[b] + R_half) and right-deletion (L_half + A_R[b]) alleles
            for b in range(B_L):
                _, rstr = right_halves[(b * 3 + 1) % Rf]
                panel.append(A_L[b] + rstr)
            for b in range(B_R):
                _, lstr = left_halves[(b * 3 + 2) % Lf]
                panel.append(lstr + A_R[b])

        rem = H - len(panel)
        base_rem = max(0, rem - dup_count)
        pair_seen = set()
        full_cands: list[str] = []
        # Guarantee every left_half and every right_half is used at least twice
        for i in range(max(Lf, Rf)):
            li = i % Lf
            ri = (i * 5 + e) % Rf
            pair_seen.add((li, ri))
            full_cands.append(left_halves[li][1] + right_halves[ri][1])
        stride = 7
        k = 0
        while len(full_cands) < base_rem:
            li = k % Lf
            ri = (k * stride + 3 + (k // Lf) * 2 + e) % Rf
            k += 1
            if (li, ri) not in pair_seen or k > 5000:
                pair_seen.add((li, ri))
                full_cands.append(left_halves[li][1] + right_halves[ri][1])

        panel.extend(full_cands[:base_rem])
        # Optional exact duplicates to test duplicate-candidate accounting
        while len(panel) < H:
            panel.append(full_cands[rng.randrange(len(full_cands))])

        rng.shuffle(panel)
        assert len(panel) == H
        for h in panel:
            assert 2 <= len(h) <= 512, f"bad hap len {len(h)}"
        epochs.append(panel)

    return K_cap, reads, epochs


def generate_edge_suite(path: Path):
    rng = random.Random(202612301)
    with path.open("w") as fh:
        # Stream E1: Minimal bounds m=1, n=2, R=1, E=3, K_cap=1
        r1 = [make_read(rng, 1, "extreme_bounds")]
        e1 = [
            ["AC", "AG", "AN", "AC"],
            ["AC", "TG", "AT"],
            ["AC", "AG", "CC"],
        ]
        write_stream(fh, 1, r1, e1)

        # Stream E2: Multi-tile seam boundaries m=128, 129, 256 + extreme underflow + N bases
        r2 = [
            make_read(rng, 128, "extreme_bounds"),
            make_read(rng, 129, "high_error_n"),
            ("A" * 256, chr(33 + 42) * 256, chr(33 + 44) * 256, chr(33 + 44) * 256, chr(33 + 16) * 256),
        ]
        p_short = "C" * 80
        s_short = "G" * 80
        e2 = [
            [p_short + "TT" + s_short, p_short + "NN" + s_short, "C" * 300, "T" * 256 + "N" * 44],
            [p_short + "GTGT" + s_short, p_short + "CTCT" + s_short, "C" * 300, p_short + "AAAA" + s_short],
            [p_short + "GTGTAC" + s_short, p_short + "CTCTAG" + s_short, "C" * 512],
            [p_short + "TT" + s_short, "C" * 512, "N" * 256 + "G" * 256],
        ]
        write_stream(fh, 8, r2, e2)

        # Stream E3: Maximum haplotype length n=512, duplicate candidates, repeated exact panels (f=0/b=0 possible)
        r3 = [make_read(rng, m, "normal") for m in (64, 130, 195, 255)]
        hA = rand_dna(rng, 512, n_prob=0.05)
        hB = hA[:200] + rand_dna(rng, 112) + hA[312:]
        hC = hA[:256] + rand_dna(rng, 256)
        hD = rand_dna(rng, 256) + hA[256:]
        e3 = [
            [hA, hA, hB, hC, hD],
            [hA, hA, hB, hC, hD],
            [hA[:180] + rand_dna(rng, 332), hA, hB, hB],
            [hA[:200] + rand_dna(rng, 112) + hA[312:], hA, hC],
            [hA, hD, hD],
        ]
        write_stream(fh, 6, r3, e3)

        # Stream E4: Maximum R=8 reads covering every modulo-4 lane alignment + homopolymer repeats
        r4 = [
            make_read(rng, 1, "homopolymer"),
            make_read(rng, 4, "homopolymer"),
            make_read(rng, 5, "homopolymer"),
            make_read(rng, 127, "homopolymer"),
            make_read(rng, 128, "homopolymer"),
            make_read(rng, 129, "homopolymer"),
            make_read(rng, 255, "homopolymer"),
            make_read(rng, 256, "homopolymer"),
        ]
        e4 = [
            ["A" * 200, "C" * 200, "A" * 100 + "T" * 100, "N" * 150 + "G" * 150],
            ["A" * 220, "A" * 100 + "G" * 20 + "T" * 100, "N" * 150 + "C" * 20 + "G" * 150],
        ]
        write_stream(fh, 16, r4, e4)

        # Stream E5: Maximum E=12 epochs and K_cap=96 with progressive multi-step extensions
        r5 = [make_read(rng, 95, "normal"), make_read(rng, 165, "high_error_n")]
        ancL = gen_distinct_strings(rng, 4, 60)
        ancR = gen_distinct_strings(rng, 4, 60)
        e5 = []
        for ep in range(12):
            panel = []
            ext_len = 8 + ep * 6
            for i in range(4):
                for j in range(4):
                    mid = rand_dna(rng, ext_len)
                    panel.append(ancL[i] + mid + ancR[j])
            e5.append(panel)
        write_stream(fh, 96, r5, e5)


def generate_causality_probe(path_a: Path, path_b: Path):
    rng_prefix = random.Random(202612302)
    K_cap, reads, epochs_all = build_active_region_stream(
        rng_prefix,
        read_lens=[133, 210],
        read_profile="normal",
        E=3,
        K_cap=40,
        H=64,
        B_L=8,
        B_R=8,
        d_L=104,
        d_R=104,
        v_L=42,
        v_R=34,
        Lf=20,
        Rf=20,
    )
    prefix_epochs = epochs_all[:3]

    rng_a = random.Random(202612303)
    _, _, tail_a = build_active_region_stream(
        rng_a,
        read_lens=[133, 210],
        read_profile="normal",
        E=3,
        K_cap=40,
        H=48,
        B_L=6,
        B_R=6,
        d_L=90,
        d_R=90,
        v_L=36,
        v_R=30,
        Lf=14,
        Rf=14,
    )

    rng_b = random.Random(202612304)
    _, _, tail_b = build_active_region_stream(
        rng_b,
        read_lens=[133, 210],
        read_profile="normal",
        E=3,
        K_cap=40,
        H=72,
        B_L=10,
        B_R=10,
        d_L=130,
        d_R=130,
        v_L=50,
        v_R=44,
        Lf=24,
        Rf=24,
    )

    with path_a.open("w") as fa:
        write_stream(fa, K_cap, reads, prefix_epochs + tail_a)
    with path_b.open("w") as fb:
        write_stream(fb, K_cap, reads, prefix_epochs + tail_b)


def generate_order_probe(path_ab: Path, path_ba: Path):
    rng1 = random.Random(202612305)
    sA = build_active_region_stream(
        rng1,
        read_lens=[145],
        read_profile="normal",
        E=5,
        K_cap=48,
        H=72,
        B_L=10,
        B_R=10,
        d_L=110,
        d_R=110,
        v_L=40,
        v_R=32,
        Lf=22,
        Rf=22,
    )
    rng2 = random.Random(202612306)
    sB = build_active_region_stream(
        rng2,
        read_lens=[90, 192],
        read_profile="high_error_n",
        E=5,
        K_cap=32,
        H=60,
        B_L=8,
        B_R=8,
        d_L=96,
        d_R=104,
        v_L=34,
        v_R=38,
        Lf=18,
        Rf=18,
        n_prob=0.06,
    )
    with path_ab.open("w") as fab:
        write_stream(fab, *sA)
        write_stream(fab, *sB)
    with path_ba.open("w") as fba:
        write_stream(fba, *sB)
        write_stream(fba, *sA)


POOLED_REGIMES = [
    # 12 distinct adversarial biomedical active-region regimes (2 independent 10-epoch streams each)
    dict(
        name="R01_balanced_phased",
        read_lens_pair=([136], [108, 176]),
        read_profile="normal",
        H=152, B_L=18, B_R=18, d_L=112, d_R=112, v_L=48, v_R=38, Lf=44, Rf=44, K_cap=64,
        n_prob=0.0, jitter=0, dup_count=0, underflow_mismatch=False,
    ),
    dict(
        name="R02_left_shifted_seam",
        read_lens_pair=([144], [96, 168]),
        read_profile="normal",
        H=150, B_L=17, B_R=17, d_L=116, d_R=108, v_L=46, v_R=44, Lf=44, Rf=44, K_cap=58,
        n_prob=0.0, jitter=0, dup_count=0, underflow_mismatch=False,
    ),
    dict(
        name="R03_right_shifted_seam",
        read_lens_pair=([152], [88, 184]),
        read_profile="normal",
        H=150, B_L=17, B_R=17, d_L=108, d_R=116, v_L=44, v_R=46, Lf=44, Rf=44, K_cap=58,
        n_prob=0.0, jitter=0, dup_count=0, underflow_mismatch=False,
    ),
    dict(
        name="R04_tight_cache_cap",
        read_lens_pair=([132], [112, 164]),
        read_profile="normal",
        H=148, B_L=18, B_R=18, d_L=114, d_R=114, v_L=48, v_R=38, Lf=42, Rf=42, K_cap=40,
        n_prob=0.0, jitter=0, dup_count=0, underflow_mismatch=False,
    ),
    dict(
        name="R05_generous_cache_trap",
        read_lens_pair=([160], [104, 172]),
        read_profile="normal",
        H=156, B_L=18, B_R=18, d_L=116, d_R=116, v_L=48, v_R=38, Lf=46, Rf=46, K_cap=96,
        n_prob=0.0, jitter=0, dup_count=0, underflow_mismatch=False,
    ),
    dict(
        name="R06_long_haplotypes",
        read_lens_pair=([140], [129, 192]),
        read_profile="normal",
        H=144, B_L=17, B_R=17, d_L=142, d_R=142, v_L=58, v_R=46, Lf=42, Rf=42, K_cap=72,
        n_prob=0.0, jitter=0, dup_count=0, underflow_mismatch=False,
    ),
    dict(
        name="R07_compact_haplotypes",
        read_lens_pair=([130], [72, 156]),
        read_profile="normal",
        H=156, B_L=18, B_R=18, d_L=102, d_R=102, v_L=44, v_R=36, Lf=44, Rf=44, K_cap=62,
        n_prob=0.0, jitter=0, dup_count=0, underflow_mismatch=False,
    ),
    dict(
        name="R08_asymmetric_anchors",
        read_lens_pair=([148], [100, 160]),
        read_profile="normal",
        H=152, B_L=16, B_R=20, d_L=118, d_R=110, v_L=46, v_R=44, Lf=44, Rf=44, K_cap=68,
        n_prob=0.0, jitter=0, dup_count=0, underflow_mismatch=False,
    ),
    dict(
        name="R09_indel_length_jitter",
        read_lens_pair=([138], [92, 180]),
        read_profile="normal",
        H=150, B_L=18, B_R=18, d_L=112, d_R=112, v_L=46, v_R=38, Lf=44, Rf=44, K_cap=66,
        n_prob=0.0, jitter=2, dup_count=0, underflow_mismatch=False,
    ),
    dict(
        name="R10_duplicate_heavy_panel",
        read_lens_pair=([142], [116, 174]),
        read_profile="normal",
        H=160, B_L=18, B_R=18, d_L=116, d_R=116, v_L=48, v_R=38, Lf=46, Rf=46, K_cap=76,
        n_prob=0.0, jitter=0, dup_count=16, underflow_mismatch=False,
    ),
    dict(
        name="R11_high_error_N_rich",
        read_lens_pair=([154], [64, 140, 196]),
        read_profile="high_error_n",
        H=148, B_L=17, B_R=17, d_L=120, d_R=120, v_L=48, v_R=38, Lf=42, Rf=42, K_cap=64,
        n_prob=0.05, jitter=0, dup_count=0, underflow_mismatch=False,
    ),
    dict(
        name="R12_multitile_underflow",
        read_lens_pair=([256], [192, 256]),
        read_profile="underflow",
        H=152, B_L=18, B_R=18, d_L=122, d_R=122, v_L=50, v_R=40, Lf=44, Rf=44, K_cap=84,
        n_prob=0.0, jitter=0, dup_count=0, underflow_mismatch=True,
    ),
]


def generate_pooled_suite(path: Path, meta_path: Path):
    meta = {"regimes": []}
    stream_idx = 0
    with path.open("w") as fh:
        for r_idx, cfg in enumerate(POOLED_REGIMES):
            r_streams = []
            for s_rep in range(2):
                seed = 2026123100 + r_idx * 17 + s_rep * 1009
                rng = random.Random(seed)
                K_cap, reads, epochs = build_active_region_stream(
                    rng,
                    read_lens=cfg["read_lens_pair"][s_rep],
                    read_profile=cfg["read_profile"],
                    E=10,
                    K_cap=cfg["K_cap"],
                    H=cfg["H"],
                    B_L=cfg["B_L"],
                    B_R=cfg["B_R"],
                    d_L=cfg["d_L"],
                    d_R=cfg["d_R"],
                    v_L=cfg["v_L"],
                    v_R=cfg["v_R"],
                    Lf=cfg["Lf"],
                    Rf=cfg["Rf"],
                    n_prob=cfg["n_prob"],
                    jitter=cfg["jitter"],
                    dup_count=cfg["dup_count"],
                    underflow_mismatch=cfg["underflow_mismatch"],
                )
                write_stream(fh, K_cap, reads, epochs)
                r_streams.append(stream_idx)
                stream_idx += 1
            meta["regimes"].append({"name": cfg["name"], "stream_indices": r_streams})
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    generate_edge_suite(out / "edge.in")
    generate_causality_probe(out / "causal_a.in", out / "causal_b.in")
    generate_order_probe(out / "order_ab.in", out / "order_ba.in")
    generate_pooled_suite(out / "pooled.in", out / "pooled_meta.json")
    print(f"Generated all suites in {out}")


if __name__ == "__main__":
    main()
