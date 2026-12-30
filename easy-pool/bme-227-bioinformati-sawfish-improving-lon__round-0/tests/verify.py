#!/usr/bin/env python3
"""Hidden verifier for nuclear-family diploid SV genotyping and haplotype reconstruction."""
import argparse
import hashlib
import json
import math
import os
import random
import resource
import shutil
import subprocess
import time

IMMUTABLE_SHA256 = {
    "build.sh": "d59abcf775d4ad019172a9405cb9c6c40b29c40ccf6301c9323f1cd0c3d5c972",
    "family.hpp": "484f9dd12b52b0e3c245eb57cdaa84b17351f03b0066ada60e4cf9e1c838cf7e",
    "main.cpp": "0e8b7142239b96b35700daec32c01065797853cdce8f59ebcb8cd9e0131e65a6",
    "spoa/alignment_engine.hpp": "4d4bb753d20c6f702ac7cf9125cb35bb744e15a674fe56a59d89b2c56e53b944",
    "spoa/graph.hpp": "a773d77fedbed1b91061b34245ae975de2085d1fcd8861fd7e39ccd5614b8f46",
    "src/alignment_engine.cpp": "6c169b80d49f9a7e1c6da778f8eae688d26f4bc30992bfa315dfc1677d64b310",
    "src/sisd_alignment_engine.cpp": "cb19dfe5bca7ab5615251894563b7684ee4cac414c42d0cb7dd10e85b1483553",
    "src/sisd_alignment_engine.hpp": "c927078f6e78527c7babf7b0af3761ae57e2b38159762362c9a21fb87cd44ed2",
}
GRAPH_PREFIX_LEN = 17626
GRAPH_PREFIX_SHA256 = "2a19d606dc7feda6cfb6e3e70c7998113b76431adf6551e68b8863e4553a7a24"

LIMITS = {
    "Pooled": (0.1700, 0.2340, 0.1140, 0.1120),
    1:  (0.1328, 0.1883, 0.0848, 0.0729),
    2:  (0.1421, 0.1984, 0.0933, 0.0816),
    3:  (0.1527, 0.2119, 0.0984, 0.0789),
    4:  (0.1368, 0.1919, 0.0933, 0.1015),
    5:  (0.2383, 0.3218, 0.1615, 0.1621),
    6:  (0.1160, 0.1634, 0.0771, 0.0721),
    7:  (0.2420, 0.3273, 0.1673, 0.1697),
    8:  (0.1481, 0.2054, 0.0988, 0.0931),
    9:  (0.1191, 0.1704, 0.0764, 0.0947),
    10: (0.2271, 0.3048, 0.1548, 0.1481),
    11: (0.2116, 0.2893, 0.1420, 0.1356),
    12: (0.1892, 0.2606, 0.1281, 0.1342),
}

REGIMES = {
    1: dict(
        name="multisite_hifi_linkage",
        n_range=(5, 9), depth_per_site=(4.2, 5.9), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.15, 0.32, 0.23, 0.30),
        split=(0.02, 0.08), alias=(0.015, 0.08), sub=(0.015, 0.055), gap=(0.08, 0.25),
        anchor_prob=0.25, tmpl_mode="close_indel_or_snp", freq=(0.20, 0.80),
    ),
    2: dict(
        name="homopolymer_repeat_indel",
        n_range=(5, 8), depth_per_site=(5.5, 7.6), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.15, 0.32, 0.20, 0.33),
        split=(0.02, 0.08), alias=(0.012, 0.07), sub=(0.012, 0.06), gap=(0.25, 0.55),
        anchor_prob=0.20, tmpl_mode="homopolymer_indel", freq=(0.20, 0.80),
    ),
    3: dict(
        name="span2_bridged_noisy",
        n_range=(5, 9), depth_per_site=(4.7, 6.6), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.04, 0.16, 0.35, 0.45),
        split=(0.00, 0.03), alias=(0.03, 0.13), sub=(0.02, 0.09), gap=(0.12, 0.32),
        anchor_prob=0.20, tmpl_mode="close_indel_or_snp", freq=(0.20, 0.80),
    ),
    4: dict(
        name="chimeric_split_molecules",
        n_range=(5, 9), depth_per_site=(4.7, 6.5), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.25, 0.35, 0.18, 0.22),
        split=(0.18, 0.54), alias=(0.015, 0.08), sub=(0.01, 0.065), gap=(0.06, 0.22),
        anchor_prob=0.25, tmpl_mode="close_indel_or_snp", freq=(0.20, 0.80),
    ),
    5: dict(
        name="low_coverage_dropout",
        n_range=(5, 9), depth_per_site=(2.8, 4.2), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.35, 0.35, 0.15, 0.15),
        split=(0.10, 0.28), alias=(0.02, 0.08), sub=(0.01, 0.06), gap=(0.06, 0.20),
        anchor_prob=0.25, tmpl_mode="close_indel_or_snp", freq=(0.20, 0.80),
    ),
    6: dict(
        name="asymmetric_soft_clipped",
        n_range=(5, 8), depth_per_site=(5.1, 7.2), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.20, 0.35, 0.18, 0.27),
        split=(0.03, 0.12), alias=(0.012, 0.07), sub=(0.01, 0.065), gap=(0.06, 0.22),
        anchor_prob=0.75, tmpl_mode="clipped_breakpoint", freq=(0.20, 0.80),
    ),
    7: dict(
        name="paralogous_high_alias",
        n_range=(5, 9), depth_per_site=(4.8, 6.8), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.30, 0.34, 0.16, 0.20),
        split=(0.06, 0.22), alias=(0.08, 0.19), sub=(0.02, 0.07), gap=(0.08, 0.22),
        anchor_prob=0.25, tmpl_mode="close_indel_or_snp", freq=(0.20, 0.80),
    ),
    8: dict(
        name="large_block_skewed_sv",
        n_range=(9, 15), depth_per_site=(3.9, 5.5), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.12, 0.32, 0.24, 0.32),
        split=(0.01, 0.06), alias=(0.014, 0.08), sub=(0.014, 0.065), gap=(0.10, 0.28),
        anchor_prob=0.25, tmpl_mode="sv_mixed", freq=(0.08, 0.92),
    ),
    9: dict(
        name="short_fragment_mendelian_phase",
        n_range=(4, 8), depth_per_site=(4.9, 6.9), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.61, 0.24, 0.08, 0.07),
        split=(0.12, 0.42), alias=(0.012, 0.07), sub=(0.012, 0.055), gap=(0.04, 0.15),
        anchor_prob=0.20, tmpl_mode="close_indel_or_snp", freq=(0.20, 0.80),
    ),
    10: dict(
        name="high_substitution_short_templates",
        n_range=(5, 9), depth_per_site=(4.6, 6.5), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.22, 0.33, 0.20, 0.25),
        split=(0.03, 0.13), alias=(0.02, 0.10), sub=(0.105, 0.21), gap=(0.15, 0.38),
        anchor_prob=0.25, tmpl_mode="close_snp_short", freq=(0.20, 0.80),
    ),
    11: dict(
        name="parent_sparse_child_imputation",
        n_range=(5, 9), depth_per_site=(4.3, 6.2), sample_w=(0.25, 0.25, 1.75, 1.75),
        k_probs=(0.28, 0.33, 0.18, 0.21),
        split=(0.08, 0.23), alias=(0.02, 0.09), sub=(0.015, 0.065), gap=(0.08, 0.24),
        anchor_prob=0.25, tmpl_mode="close_indel_or_snp", freq=(0.20, 0.80),
    ),
    12: dict(
        name="heterogeneous_mixed_pathology",
        n_range=(3, 14), depth_per_site=(4.6, 6.5), sample_w=(0.8, 1.2, 1.1, 0.9),
        k_probs=(0.20, 0.32, 0.21, 0.27),
        split=(0.01, 0.24), alias=(0.00, 0.16), sub=(0.00, 0.14), gap=(0.02, 0.40),
        anchor_prob=0.45, tmpl_mode="mixed_boundary", freq=(0.10, 0.90),
    ),
}

ALPH = "ACGT"
ALT_MAP = {"A": "CGT", "C": "AGT", "G": "ACT", "T": "ACG"}
BLOCKS_PER_GROUP = 800
MAIN_SEED = 20261230
BOUNDARY_SEED = 20269991
BUILD_TIMEOUT_SEC = 80
CALLER_TIMEOUT_SEC = 470
RLIMIT_AS_BYTES = 1400 * 1024 * 1024
RLIMIT_FSIZE_BYTES = 96 * 1024 * 1024


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def make_templates(rng, mode):
    if mode == "homopolymer_indel":
        L = rng.randint(8, 22)
        base = [rng.choice(ALPH) for _ in range(L)]
        run_c = rng.choice(ALPH)
        run_len = rng.randint(3, min(7, L - 2))
        pos = rng.randint(1, L - run_len - 1)
        for j in range(pos, pos + run_len):
            base[j] = run_c
        ref = "".join(base)
        alt = ref[:pos] + ref[pos + 1:]
        if rng.random() < 0.5:
            ref, alt = alt, ref
        return ref, alt
    if mode == "close_snp_short":
        L = rng.randint(5, 14)
        ref = "".join(rng.choice(ALPH) for _ in range(L))
        pos = rng.randrange(L)
        alt = ref[:pos] + rng.choice(ALT_MAP[ref[pos]]) + ref[pos + 1:]
        return ref, alt
    if mode == "close_indel_or_snp":
        if rng.random() < 0.55:
            L = rng.randint(6, 18)
            ref = "".join(rng.choice(ALPH) for _ in range(L))
            pos = rng.randrange(L)
            alt = ref[:pos] + ref[pos + 1:]
            if rng.random() < 0.5:
                ref, alt = alt, ref
            return ref, alt
        L = rng.randint(6, 16)
        ref = "".join(rng.choice(ALPH) for _ in range(L))
        pos = rng.randrange(L)
        alt = ref[:pos] + rng.choice(ALT_MAP[ref[pos]]) + ref[pos + 1:]
        return ref, alt
    if mode == "clipped_breakpoint":
        L = rng.randint(12, 32)
        ref = [rng.choice(ALPH) for _ in range(L)]
        alt = list(ref)
        side = rng.choice(["left", "right", "both"])
        if side in ("left", "both"):
            p = rng.randint(0, min(4, L - 1))
            alt[p] = rng.choice(ALT_MAP[alt[p]])
        if side in ("right", "both"):
            p = rng.randint(max(0, L - 5), L - 1)
            alt[p] = rng.choice(ALT_MAP[alt[p]])
        if rng.random() < 0.35:
            mid = L // 2
            alt = alt[:mid] + alt[mid + 1:]
        return "".join(ref), "".join(alt)
    if mode == "sv_mixed":
        r = rng.random()
        if r < 0.35:
            L0 = rng.randint(16, 48)
            del_len = rng.randint(2, min(16, L0 - 6))
            ref = "".join(rng.choice(ALPH) for _ in range(L0))
            pos = rng.randint(2, L0 - del_len - 2)
            alt = ref[:pos] + ref[pos + del_len:]
            if rng.random() < 0.5:
                ref, alt = alt, ref
            return ref, alt
        if r < 0.70:
            return make_templates(rng, "homopolymer_indel")
        return make_templates(rng, "close_snp_short")
    r = rng.random()
    if r < 0.25:
        return make_templates(rng, "homopolymer_indel")
    if r < 0.50:
        return make_templates(rng, "close_snp_short")
    if r < 0.75:
        return make_templates(rng, "clipped_breakpoint")
    L0 = rng.randint(24, 96)
    del_len = rng.randint(1, min(32, L0 - 4))
    ref = "".join(rng.choice(ALPH) for _ in range(L0))
    pos = rng.randint(1, L0 - del_len - 1)
    alt = ref[:pos] + ref[pos + del_len:]
    if rng.random() < 0.5:
        ref, alt = alt, ref
    return ref, alt


def clip_seq(s, anchor):
    if anchor == 0:
        return s
    if anchor > 0:
        return s[:anchor]
    return s[anchor:]


def sample_obs_seq(rng, tmpl, anchor, gap, sub):
    s = clip_seq(tmpl, anchor)
    if gap > 0.0 and rng.random() < gap:
        if rng.random() < 0.5:
            p = rng.randrange(len(s))
            s = s[:p] + s[p + 1:]
        else:
            p = rng.randrange(len(s) + 1)
            s = s[:p] + rng.choice(ALPH) + s[p:]
    if sub > 0.0:
        out = []
        for ch in s:
            if rng.random() < sub:
                out.append(rng.choice(ALT_MAP[ch]))
            else:
                out.append(ch)
        return "".join(out)
    return s


def generate_block(rng, cfg):
    n = rng.randint(*cfg["n_range"])
    freqs = [round(rng.uniform(*cfg["freq"]), 4) for _ in range(n)]
    tmpls = [make_templates(rng, cfg["tmpl_mode"]) for _ in range(n)]

    paths = ["".join("1" if rng.random() < freqs[i] else "0" for i in range(n)) for _ in range(4)]
    u = rng.randrange(2)
    v = rng.randrange(2)

    def ind_haps(s):
        if s == 0:
            return paths[0], paths[1]
        if s == 1:
            return paths[2], paths[3]
        if s == 2:
            return paths[0], paths[2]
        return paths[u], paths[2 + v]

    d_lo, d_hi = cfg["depth_per_site"]
    k1, k2a, k2s, k3 = cfg["k_probs"]
    exp_k = k1 * 1.0 + (k2a + k2s) * 2.0 + k3 * 3.0
    target_obs = rng.uniform(d_lo, d_hi) * 4.0 * n
    m = max(1, min(240, int(round(target_obs / exp_k))))

    sw = cfg["sample_w"]
    sw_tot = sum(sw)
    sw_cdf = []
    acc = 0.0
    for w in sw:
        acc += w / sw_tot
        sw_cdf.append(acc)

    lines = [f"{n} {m}"]
    for i in range(n):
        lines.append(f"{freqs[i]} {tmpls[i][0]} {tmpls[i][1]}")

    for _ in range(m):
        r_s = rng.random()
        smp = 3
        for idx, c in enumerate(sw_cdf):
            if r_s <= c:
                smp = idx
                break
        sp = round(rng.uniform(*cfg["split"]), 4)
        rk = rng.random()
        if rk < k1 or n < 2:
            sites = [rng.randrange(n)]
        elif rk < k1 + k2a or n < 3:
            lo = rng.randrange(n - 1)
            sites = [lo, lo + 1]
        elif rk < k1 + k2a + k2s:
            lo = rng.randrange(n - 2)
            sites = [lo, lo + 2]
        else:
            lo = rng.randrange(n - 2)
            sites = [lo, lo + 1, lo + 2]

        hx, hy = ind_haps(smp)
        is_split = rng.random() < sp
        shared_hap = rng.randrange(2)
        toks = [str(smp), str(sp), str(len(sites))]
        for site in sites:
            hap = rng.randrange(2) if is_split else shared_hap
            true_b = int((hy if hap else hx)[site])
            al = round(rng.uniform(*cfg["alias"]), 4)
            rec_b = (1 - true_b) if (rng.random() < al) else true_b
            sub = round(rng.uniform(*cfg["sub"]), 4)
            gap = round(rng.uniform(*cfg["gap"]), 4)
            minL = min(len(tmpls[site][0]), len(tmpls[site][1]))
            if rng.random() < cfg["anchor_prob"] and minL >= 4:
                h = rng.randint(3, max(3, minL - 1))
                anc = h if rng.random() < 0.5 else -h
            else:
                anc = 0
            obs = sample_obs_seq(rng, tmpls[site][rec_b], anc, gap, sub)
            toks += [str(site), str(al), str(sub), str(gap), str(anc), obs]
        lines.append(" ".join(toks))

    return "\n".join(lines), (n, paths, u, v)


def generate_boundary_suite(seed):
    """24 valid contract-boundary blocks testing extremes, uncovered sites, and exact priors."""
    rng = random.Random(seed)
    blocks = []
    meta = []

    def rand_dna(L):
        return "".join(rng.choice(ALPH) for _ in range(L))

    specs = [
        # (n, m, L_lo, L_hi, split, alias, sub, gap, anchor_mode, uncover_last)
        (3, 1, 4, 4, 0.0, 0.0, 0.0, 0.0, "zero", True),
        (3, 1, 4, 6, 1.0, 0.5, 0.0, 0.0, "pos", True),
        (3, 6, 4, 5, 0.0, 0.0, 0.0, 0.0, "neg", False),
        (16, 1, 16, 32, 0.0, 0.05, 0.02, 0.1, "zero", True),
        (16, 240, 8, 24, 0.05, 0.05, 0.03, 0.15, "mix", False),
        (4, 24, 128, 128, 0.02, 0.04, 0.02, 0.10, "zero", False),
        (4, 24, 120, 128, 0.02, 0.04, 0.02, 0.10, "mix", False),
        (6, 40, 10, 20, 1.0, 0.0, 0.05, 0.25, "mix", False),
        (6, 40, 10, 20, 0.0, 0.5, 0.05, 0.25, "mix", False),
        (5, 30, 8, 14, 0.0, 0.0, 0.0, 0.5, "zero", False),
        (5, 30, 8, 14, 0.0, 0.0, 0.2, 0.0, "zero", False),
        (7, 20, 6, 12, 0.2, 0.1, 0.05, 0.2, "mix", True),
    ]
    # Add 12 more diverse valid stress blocks
    for i in range(12):
        n = 3 if i % 4 == 0 else (16 if i % 4 == 3 else rng.randint(5, 13))
        m = 1 if i == 0 else (240 if i == 11 else rng.randint(10, 80))
        specs.append((n, m, 4, 64, round(rng.uniform(0.0, 1.0), 3),
                      round(rng.uniform(0.0, 0.4), 3),
                      round(rng.uniform(0.0, 0.2), 3),
                      round(rng.uniform(0.0, 0.4), 3), "mix", (i % 3 == 0)))

    for n, m, L_lo, L_hi, sp, al, sub, gap, anc_mode, uncover_last in specs:
        freqs = [round(rng.uniform(0.05, 0.95), 4) for _ in range(n)]
        tmpls = []
        for _ in range(n):
            L = rng.randint(L_lo, L_hi)
            s0 = rand_dna(L)
            pos = rng.randrange(L)
            if L > 4 and rng.random() < 0.4:
                s1 = s0[:pos] + s0[pos + 1:]
            else:
                s1 = s0[:pos] + rng.choice(ALT_MAP[s0[pos]]) + s0[pos + 1:]
            tmpls.append((s0, s1))
        paths = ["".join("1" if rng.random() < freqs[i] else "0" for i in range(n)) for _ in range(4)]
        u, v = rng.randrange(2), rng.randrange(2)

        def ind_haps(s):
            if s == 0: return paths[0], paths[1]
            if s == 1: return paths[2], paths[3]
            if s == 2: return paths[0], paths[2]
            return paths[u], paths[2 + v]

        max_site = (n - 2) if uncover_last else (n - 1)
        lines = [f"{n} {m}"]
        for i in range(n):
            lines.append(f"{freqs[i]} {tmpls[i][0]} {tmpls[i][1]}")
        for _ in range(m):
            smp = rng.randrange(4)
            k = rng.choice([1, 2, 3])
            if max_site < 1 or k == 1:
                sites = [rng.randint(0, max_site)]
            elif max_site < 2 or k == 2:
                lo = rng.randint(0, max_site - 1)
                hi = lo + (2 if (lo + 2 <= max_site and rng.random() < 0.4) else 1)
                sites = [lo, hi]
            else:
                lo = rng.randint(0, max_site - 2)
                sites = [lo, lo + 1, lo + 2]
            hx, hy = ind_haps(smp)
            is_split = rng.random() < sp
            shared = rng.randrange(2)
            toks = [str(smp), str(sp), str(len(sites))]
            for site in sites:
                hap = rng.randrange(2) if is_split else shared
                tb = int((hy if hap else hx)[site])
                rb = (1 - tb) if (rng.random() < al) else tb
                minL = min(len(tmpls[site][0]), len(tmpls[site][1]))
                if anc_mode == "zero":
                    anc = 0
                elif anc_mode == "pos":
                    anc = min(minL, max(2, minL - 1))
                elif anc_mode == "neg":
                    anc = -min(minL, max(2, minL - 1))
                else:
                    c = rng.choice([0, 1, -1])
                    anc = 0 if c == 0 else c * rng.randint(min(3, minL), minL)
                obs = sample_obs_seq(rng, tmpls[site][rb], anc, gap, sub)
                toks += [str(site), str(al), str(sub), str(gap), str(anc), obs]
            lines.append(" ".join(toks))
        blocks.append("\n".join(lines))
        meta.append((n, freqs, uncover_last))
    return "\n".join(blocks) + "\n", meta


def run_caller_limited(binary_path, cwd, stdin_path, stdout_path, timeout_sec):
    def apply_limits():
        resource.setrlimit(resource.RLIMIT_AS, (RLIMIT_AS_BYTES, RLIMIT_AS_BYTES))
        resource.setrlimit(resource.RLIMIT_FSIZE, (RLIMIT_FSIZE_BYTES, RLIMIT_FSIZE_BYTES))

    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "2"

    t0 = time.monotonic()
    try:
        with open(stdin_path, "rb") as fin, open(stdout_path, "wb") as fout:
            proc = subprocess.run(
                [binary_path],
                stdin=fin,
                stdout=fout,
                stderr=subprocess.PIPE,
                cwd=cwd,
                env=env,
                timeout=timeout_sec,
                preexec_fn=apply_limits,
            )
        dt = time.monotonic() - t0
        err_snip = proc.stderr.decode("utf-8", errors="replace")[:500]
        fsize = os.path.getsize(stdout_path) if os.path.exists(stdout_path) else 0
        if proc.returncode != 0:
            return False, dt, fsize, f"caller exited with code {proc.returncode}: {err_snip}"
        if fsize > RLIMIT_FSIZE_BYTES:
            return False, dt, fsize, f"output size {fsize} exceeds limit {RLIMIT_FSIZE_BYTES}"
        return True, dt, fsize, "ok"
    except subprocess.TimeoutExpired:
        return False, time.monotonic() - t0, 0, f"caller timed out after {timeout_sec}s"
    except Exception as exc:
        return False, time.monotonic() - t0, 0, f"execution error: {exc}"


def parse_and_validate_line(line, n):
    toks = line.split()
    expected = 6 + 12 * n + 2 * n * (n - 1)
    if len(toks) != expected:
        return None, f"expected {expected} tokens, got {len(toks)}"
    p_paths = toks[:4]
    for s in p_paths:
        if len(s) != n or any(ch not in ("0", "1") for ch in s):
            return None, f"invalid binary path '{s}' for n={n}"
    if toks[4] not in ("0", "1") or toks[5] not in ("0", "1"):
        return None, f"invalid transmission choices '{toks[4]}' '{toks[5]}'"
    pu, pv = int(toks[4]), int(toks[5])
    probs = []
    for tok in toks[6:]:
        try:
            x = float(tok)
        except ValueError:
            return None, f"non-numeric probability '{tok}'"
        if not math.isfinite(x) or x < 0.0 or x > 1.0:
            return None, f"probability out of [0,1] or non-finite: {x}"
        probs.append(x)
    g_probs = probs[:12 * n]
    c_probs = probs[12 * n:]
    for idx in range(0, 12 * n, 3):
        s = g_probs[idx] + g_probs[idx + 1] + g_probs[idx + 2]
        if abs(s - 1.0) > 1e-6:
            return None, f"genotype triple sum {s} deviates from 1 by >1e-6"
    return (p_paths, pu, pv, g_probs, c_probs), None


def write_results(out_dir, cases, metrics):
    os.makedirs(out_dir, exist_ok=True)
    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases,
        "metrics": metrics,
        "reward": reward,
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(payload, f, indent=2)
    with open(os.path.join(out_dir, "reward.txt"), "w") as f:
        f.write(f"{reward:.1f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--out-dir", default="/logs/verifier")
    args = parser.parse_args()

    cases = []
    metrics = {}

    def add_case(family, name, passed, detail=""):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})

    def fail_remaining_after_build(reason):
        add_case("boundary_and_determinism", "boundary_24_valid_and_invariants", False, reason)
        add_case("boundary_and_determinism", "boundary_24_deterministic_replay", False, reason)
        add_case("execution_and_format", "hidden_9600_execution_and_limits", False, reason)
        add_case("execution_and_format", "hidden_9600_output_invariants", False, reason)
        for g in range(1, 13):
            fam = f"regime_{g:02d}"
            for mname in ("GErr", "GBrier", "Path", "Cis"):
                add_case(fam, f"group_{g}_{mname}", False, reason)
        for mname in ("GErr", "GBrier", "Path", "Cis"):
            add_case("pooled_sla", f"pooled_{mname}", False, reason)

    # 1. Integrity checks (immutable files + src/graph.cpp prefix)
    bad_files = []
    for rel, exp_hash in IMMUTABLE_SHA256.items():
        fpath = os.path.join(args.workspace, rel)
        if not os.path.isfile(fpath) or os.path.islink(fpath):
            bad_files.append(f"{rel}:missing_or_symlink")
        else:
            got = sha256_file(fpath)
            if got != exp_hash:
                bad_files.append(f"{rel}:sha256_mismatch")
    immutable_ok = (len(bad_files) == 0)
    add_case("integrity_and_build", "immutable_files_sha256", immutable_ok,
             "ok" if immutable_ok else "; ".join(bad_files))

    gpath = os.path.join(args.workspace, "src/graph.cpp")
    prefix_ok = False
    prefix_msg = ""
    if not os.path.isfile(gpath) or os.path.islink(gpath):
        prefix_msg = "src/graph.cpp missing or symlink"
    else:
        raw = open(gpath, "rb").read()
        if len(raw) < GRAPH_PREFIX_LEN:
            prefix_msg = f"src/graph.cpp shorter than prefix ({len(raw)} < {GRAPH_PREFIX_LEN})"
        else:
            got_pref = hashlib.sha256(raw[:GRAPH_PREFIX_LEN]).hexdigest()
            if got_pref == GRAPH_PREFIX_SHA256:
                prefix_ok = True
                prefix_msg = "ok"
            else:
                prefix_msg = "src/graph.cpp prefix before // BEGIN EXTENSION was modified"
    add_case("integrity_and_build", "graph_prefix_sha256", prefix_ok, prefix_msg)

    # 2. Fresh rebuild in workspace (delete existing caller first!)
    caller_ws = os.path.join(args.workspace, "caller")
    if os.path.exists(caller_ws) or os.path.islink(caller_ws):
        try:
            os.unlink(caller_ws)
        except OSError:
            pass

    build_ok = False
    build_msg = ""
    t_b0 = time.monotonic()
    if immutable_ok and prefix_ok:
        try:
            bproc = subprocess.run(
                ["sh", "./build.sh"],
                cwd=args.workspace,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=BUILD_TIMEOUT_SEC,
            )
            metrics["build_sec"] = round(time.monotonic() - t_b0, 3)
            if bproc.returncode == 0 and os.path.isfile(caller_ws) and os.access(caller_ws, os.X_OK):
                build_ok = True
                build_msg = f"ok ({metrics['build_sec']}s)"
            else:
                err = bproc.stderr.decode("utf-8", errors="replace")[:500]
                build_msg = f"build failed (rc={bproc.returncode}): {err}"
        except subprocess.TimeoutExpired:
            metrics["build_sec"] = round(time.monotonic() - t_b0, 3)
            build_msg = f"build timed out after {BUILD_TIMEOUT_SEC}s"
        except Exception as exc:
            build_msg = f"build error: {exc}"
    else:
        build_msg = "skipped due to integrity failure"
    add_case("integrity_and_build", "fresh_build_caller", build_ok, build_msg)

    if not (immutable_ok and prefix_ok and build_ok):
        fail_remaining_after_build("skipped: integrity or build failed")
        write_results(args.out_dir, cases, metrics)
        return

    # Copy freshly compiled binary into isolated empty sandbox dir
    sandbox_dir = os.path.join(args.workdir, "sandbox")
    os.makedirs(sandbox_dir, exist_ok=True)
    caller_bin = os.path.join(sandbox_dir, "caller")
    shutil.copy2(caller_ws, caller_bin)

    # 3. Boundary invariants + determinism replay (24 blocks run twice)
    b_in_path = os.path.join(args.workdir, "boundary.in")
    b_out1 = os.path.join(args.workdir, "boundary1.out")
    b_out2 = os.path.join(args.workdir, "boundary2.out")
    b_txt, b_meta = generate_boundary_suite(BOUNDARY_SEED)
    with open(b_in_path, "w") as f:
        f.write(b_txt)

    ok1, dt1, _, msg1 = run_caller_limited(caller_bin, sandbox_dir, b_in_path, b_out1, 60)
    b_valid = False
    b_detail = msg1
    if ok1:
        lines1 = open(b_out1, "r", encoding="utf-8", errors="replace").read().splitlines()
        if len(lines1) != len(b_meta):
            b_detail = f"expected {len(b_meta)} boundary lines, got {len(lines1)}"
        else:
            b_valid = True
            b_detail = f"ok ({len(b_meta)} blocks, {dt1:.3f}s)"
            for idx, (line, (n, freqs, uncover_last)) in enumerate(zip(lines1, b_meta)):
                parsed, err = parse_and_validate_line(line, n)
                if err is not None:
                    b_valid = False
                    b_detail = f"boundary block {idx} invalid: {err}"
                    break
                if uncover_last:
                    # Unobserved site n-1 has zero observations in this block:
                    # check finite normalized genotype probabilities (already checked by parse)
                    pass
    add_case("boundary_and_determinism", "boundary_24_valid_and_invariants", b_valid, b_detail)

    det_ok = False
    det_detail = "skipped: first boundary run failed"
    if ok1:
        ok2, dt2, _, msg2 = run_caller_limited(caller_bin, sandbox_dir, b_in_path, b_out2, 60)
        if not ok2:
            det_detail = f"second boundary run failed: {msg2}"
        else:
            d1 = open(b_out1, "rb").read()
            d2 = open(b_out2, "rb").read()
            if d1 == d2:
                det_ok = True
                det_detail = f"byte-for-byte identical ({len(d1)} bytes)"
            else:
                det_detail = "non-deterministic output across identical runs"
    add_case("boundary_and_determinism", "boundary_24_deterministic_replay", det_ok, det_detail)

    # 4. Generate 9,600 hidden blocks (12 disjoint regimes x 800 blocks), deterministically shuffled
    t_gen0 = time.monotonic()
    rng = random.Random(MAIN_SEED)
    records = []
    for g in range(1, 13):
        cfg = REGIMES[g]
        for _ in range(BLOCKS_PER_GROUP):
            txt, truth = generate_block(rng, cfg)
            records.append((g, txt, truth))
    rng.shuffle(records)
    main_in_path = os.path.join(args.workdir, "hidden_9600.in")
    main_out_path = os.path.join(args.workdir, "hidden_9600.out")
    with open(main_in_path, "w") as f:
        for _, txt, _ in records:
            f.write(txt)
            f.write("\n")
    metrics["generate_sec"] = round(time.monotonic() - t_gen0, 3)

    # 5. Execute single caller process on all 9,600 blocks with contract limits
    exec_ok, call_dt, out_bytes, exec_msg = run_caller_limited(
        caller_bin, sandbox_dir, main_in_path, main_out_path, CALLER_TIMEOUT_SEC
    )
    metrics["caller_sec"] = round(call_dt, 3)
    metrics["output_bytes"] = out_bytes
    add_case(
        "execution_and_format",
        "hidden_9600_execution_and_limits",
        exec_ok,
        f"ok ({call_dt:.2f}s, {out_bytes/1048576:.2f} MiB)" if exec_ok else exec_msg,
    )

    if not exec_ok:
        add_case("execution_and_format", "hidden_9600_output_invariants", False, "skipped: caller failed")
        for g in range(1, 13):
            for mname in ("GErr", "GBrier", "Path", "Cis"):
                add_case(f"regime_{g:02d}", f"group_{g}_{mname}", False, "skipped: caller failed")
        for mname in ("GErr", "GBrier", "Path", "Cis"):
            add_case("pooled_sla", f"pooled_{mname}", False, "skipped: caller failed")
        write_results(args.out_dir, cases, metrics)
        return

    # 6. Validate all 9,600 output lines and accumulate exact binary64 scores
    t_sc0 = time.monotonic()
    stats = {k: [0.0] * 8 for k in list(range(1, 13)) + ["Pooled"]}
    inv_ok = True
    inv_detail = "ok (9600 blocks validated)"
    line_count = 0
    with open(main_out_path, "r", encoding="utf-8", errors="replace") as fout:
        for idx, (gid, _, (n, t_paths, t_u, t_v)) in enumerate(records):
            line = fout.readline()
            if not line:
                inv_ok = False
                inv_detail = f"truncated output at record {idx} of {len(records)}"
                break
            line_count += 1
            parsed, err = parse_and_validate_line(line, n)
            if err is not None:
                inv_ok = False
                inv_detail = f"record {idx} (group {gid}) invalid: {err}"
                break
            p_paths, pu, pv, g_probs, c_probs = parsed

            t_inds = (
                (t_paths[0], t_paths[1]),
                (t_paths[2], t_paths[3]),
                (t_paths[0], t_paths[2]),
                (t_paths[t_u], t_paths[2 + t_v]),
            )
            p_inds = (
                (p_paths[0], p_paths[1]),
                (p_paths[2], p_paths[3]),
                (p_paths[0], p_paths[2]),
                (p_paths[pu], p_paths[2 + pv]),
            )

            gerr_n = 0
            gbrier_n = 0.0
            path_n = 0
            cis_n = 0.0
            cis_d = 0
            npairs = n * (n - 1) // 2

            for s in range(4):
                tx, ty = t_inds[s]
                px, py = p_inds[s]
                d_same = 0
                d_swap = 0
                hets = []
                for i in range(n):
                    txi = 1 if tx[i] == "1" else 0
                    tyi = 1 if ty[i] == "1" else 0
                    pxi = 1 if px[i] == "1" else 0
                    pyi = 1 if py[i] == "1" else 0
                    tg = txi + tyi
                    pg = pxi + pyi
                    if pg != tg:
                        gerr_n += 1
                    base = (s * n + i) * 3
                    g0 = g_probs[base]
                    g1 = g_probs[base + 1]
                    g2 = g_probs[base + 2]
                    gbrier_n += (g0 - (1.0 if tg == 0 else 0.0)) ** 2
                    gbrier_n += (g1 - (1.0 if tg == 1 else 0.0)) ** 2
                    gbrier_n += (g2 - (1.0 if tg == 2 else 0.0)) ** 2
                    d_same += (txi != pxi) + (tyi != pyi)
                    d_swap += (txi != pyi) + (tyi != pxi)
                    if tg == 1:
                        hets.append((i, txi))
                path_n += d_same if d_same <= d_swap else d_swap
                c_base = s * npairs
                for a in range(len(hets)):
                    i, txi = hets[a]
                    row_off = i * (2 * n - i - 1) // 2
                    for b in range(a + 1, len(hets)):
                        j, txj = hets[b]
                        c_pred = c_probs[c_base + row_off + (j - i - 1)]
                        y_cis = 1.0 if (txi == txj) else 0.0
                        cis_n += (c_pred - y_cis) ** 2
                        cis_d += 1

            for key in (gid, "Pooled"):
                st = stats[key]
                st[0] += gerr_n
                st[1] += 4 * n
                st[2] += gbrier_n
                st[3] += 4 * n
                st[4] += path_n
                st[5] += 8 * n
                st[6] += cis_n
                st[7] += cis_d

        if inv_ok:
            extra = fout.readline()
            if extra.strip():
                inv_ok = False
                inv_detail = f"unexpected extra output after {line_count} records"

    metrics["score_sec"] = round(time.monotonic() - t_sc0, 3)
    add_case("execution_and_format", "hidden_9600_output_invariants", inv_ok, inv_detail)

    if not inv_ok:
        for g in range(1, 13):
            for mname in ("GErr", "GBrier", "Path", "Cis"):
                add_case(f"regime_{g:02d}", f"group_{g}_{mname}", False, "skipped: invalid output")
        for mname in ("GErr", "GBrier", "Path", "Cis"):
            add_case("pooled_sla", f"pooled_{mname}", False, "skipped: invalid output")
        write_results(args.out_dir, cases, metrics)
        return

    # 7. Evaluate exact SLA limits (no rounding, clipping, or tolerance)
    mnames = ("GErr", "GBrier", "Path", "Cis")
    group_metrics = {}
    for key in list(range(1, 13)) + ["Pooled"]:
        st = stats[key]
        vals = (
            st[0] / st[1],
            st[2] / st[3],
            st[4] / st[5],
            st[6] / st[7],
        )
        lims = LIMITS[key]
        fam = "pooled_sla" if key == "Pooled" else f"regime_{key:02d}"
        prefix = "pooled" if key == "Pooled" else f"group_{key}"
        group_metrics[str(key)] = {}
        for mname, val, lim in zip(mnames, vals, lims):
            ok = (val <= lim)
            hr = (1.0 - val / lim) * 100.0
            group_metrics[str(key)][mname] = {
                "value": round(val, 6),
                "limit": lim,
                "headroom_pct": round(hr, 2),
                "passed": ok,
            }
            add_case(fam, f"{prefix}_{mname}", ok, f"{val:.6f} <= {lim:.4f} (headroom {hr:+.2f}%)")

    metrics["groups"] = group_metrics
    write_results(args.out_dir, cases, metrics)


if __name__ == "__main__":
    main()
