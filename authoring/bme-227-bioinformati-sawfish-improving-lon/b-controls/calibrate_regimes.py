#!/usr/bin/env python3
"""Role B independent 12-regime generator and calibration harness (strictly from CONTRACT.md)."""
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time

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

ALPH = "ACGT"
ALT_MAP = {"A": "CGT", "C": "AGT", "G": "ACT", "T": "ACG"}


def make_templates(rng, mode):
    """Generate (ref, alt) templates of length 4..128 strictly valid under CONTRACT.md."""
    if mode == "homopolymer_indel":
        # 1-bp indel in a homopolymer or tandem repeat, 8..22 bp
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
    elif mode == "close_snp_short":
        # Short 5..14 bp differing by 1 SNP (hard under high substitution!)
        L = rng.randint(5, 14)
        ref = "".join(rng.choice(ALPH) for _ in range(L))
        pos = rng.randrange(L)
        alt = ref[:pos] + rng.choice(ALT_MAP[ref[pos]]) + ref[pos + 1:]
        return ref, alt
    elif mode == "close_indel_or_snp":
        if rng.random() < 0.55:
            L = rng.randint(6, 18)
            ref = "".join(rng.choice(ALPH) for _ in range(L))
            pos = rng.randrange(L)
            alt = ref[:pos] + ref[pos + 1:]
            if rng.random() < 0.5:
                ref, alt = alt, ref
            return ref, alt
        else:
            L = rng.randint(6, 16)
            ref = "".join(rng.choice(ALPH) for _ in range(L))
            pos = rng.randrange(L)
            alt = ref[:pos] + rng.choice(ALT_MAP[ref[pos]]) + ref[pos + 1:]
            return ref, alt
    elif mode == "clipped_breakpoint":
        # Templates 12..32 bp with differences concentrated near left or right ends, plus occasional middle SNP
        L = rng.randint(12, 32)
        ref = list(rng.choice(ALPH) for _ in range(L))
        alt = list(ref)
        # Put 1 diff near left, 1 near right, or a 1-bp shift near one end
        side = rng.choice(["left", "right", "both"])
        if side in ("left", "both"):
            p = rng.randint(0, min(4, L - 1))
            alt[p] = rng.choice(ALT_MAP[alt[p]])
        if side in ("right", "both"):
            p = rng.randint(max(0, L - 5), L - 1)
            alt[p] = rng.choice(ALT_MAP[alt[p]])
        if rng.random() < 0.35:
            # 1-bp indel in middle
            mid = L // 2
            alt = alt[:mid] + alt[mid + 1:]
        return "".join(ref), "".join(alt)
    elif mode == "sv_mixed":
        # Mix of larger SV indels (10..64 bp, total up to 128) and close 1-bp indels/SNPs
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
        elif r < 0.7:
            return make_templates(rng, "homopolymer_indel")
        else:
            return make_templates(rng, "close_snp_short")
    else:  # mixed_boundary
        r = rng.random()
        if r < 0.25:
            return make_templates(rng, "homopolymer_indel")
        elif r < 0.50:
            return make_templates(rng, "close_snp_short")
        elif r < 0.75:
            return make_templates(rng, "clipped_breakpoint")
        else:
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


# 12 distinct acquisition regimes (group_id -> config dict)
REGIMES = {
    # Group 1: Standard HiFi multi-site linkage (strong k=2,3 + skip spans)
    1: dict(
        n_range=(5, 9), depth_per_site=(4.2, 5.9), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.15, 0.32, 0.23, 0.30),
        split=(0.02, 0.08), alias=(0.015, 0.08), sub=(0.015, 0.055), gap=(0.08, 0.25),
        anchor_prob=0.25, tmpl_mode="close_indel_or_snp", freq=(0.20, 0.80),
    ),
    # Group 2: Homopolymer / tandem-repeat indel ambiguity with high gap rate
    2: dict(
        n_range=(5, 8), depth_per_site=(5.5, 7.6), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.15, 0.32, 0.20, 0.33),
        split=(0.02, 0.08), alias=(0.012, 0.07), sub=(0.012, 0.06), gap=(0.25, 0.55),
        anchor_prob=0.20, tmpl_mode="homopolymer_indel", freq=(0.20, 0.80),
    ),
    # Group 3: Ultra-long bridged span-2 molecules (high k=3 & skip {t-2,t}) under site noise
    3: dict(
        n_range=(5, 9), depth_per_site=(4.7, 6.6), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.04, 0.16, 0.35, 0.45),
        split=(0.00, 0.03), alias=(0.03, 0.13), sub=(0.02, 0.09), gap=(0.12, 0.32),
        anchor_prob=0.20, tmpl_mode="close_indel_or_snp", freq=(0.20, 0.80),
    ),
    # Group 4: High-chimera / heterogeneous split-molecule regime
    4: dict(
        n_range=(5, 9), depth_per_site=(4.7, 6.5), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.25, 0.35, 0.18, 0.22),
        split=(0.18, 0.54), alias=(0.015, 0.08), sub=(0.01, 0.065), gap=(0.06, 0.22),
        anchor_prob=0.25, tmpl_mode="close_indel_or_snp", freq=(0.20, 0.80),
    ),
    # Group 5: Low-coverage / sparse dropout nuclear family
    5: dict(
        n_range=(5, 9), depth_per_site=(2.8, 4.2), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.35, 0.35, 0.15, 0.15),
        split=(0.10, 0.28), alias=(0.02, 0.08), sub=(0.01, 0.06), gap=(0.06, 0.20),
        anchor_prob=0.25, tmpl_mode="close_indel_or_snp", freq=(0.20, 0.80),
    ),
    # Group 6: Asymmetric soft-clipped breakpoint reads (heavy anchor +h/-h)
    6: dict(
        n_range=(5, 8), depth_per_site=(5.1, 7.2), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.20, 0.35, 0.18, 0.27),
        split=(0.03, 0.12), alias=(0.012, 0.07), sub=(0.01, 0.065), gap=(0.06, 0.22),
        anchor_prob=0.75, tmpl_mode="clipped_breakpoint", freq=(0.20, 0.80),
    ),
    # Group 7: Segmental-duplication / high-alias paralogous confusion
    7: dict(
        n_range=(5, 9), depth_per_site=(4.8, 6.8), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.30, 0.34, 0.16, 0.20),
        split=(0.06, 0.22), alias=(0.08, 0.19), sub=(0.02, 0.07), gap=(0.08, 0.22),
        anchor_prob=0.25, tmpl_mode="close_indel_or_snp", freq=(0.20, 0.80),
    ),
    # Group 8: Large blocks (n=9..15), mixed SVs & skewed allele frequencies
    8: dict(
        n_range=(9, 15), depth_per_site=(3.9, 5.5), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.12, 0.32, 0.24, 0.32),
        split=(0.01, 0.06), alias=(0.014, 0.08), sub=(0.014, 0.065), gap=(0.10, 0.28),
        anchor_prob=0.25, tmpl_mode="sv_mixed", freq=(0.08, 0.92),
    ),
    # Group 9: Short-fragment / Mendelian-phasing-dominated regime
    9: dict(
        n_range=(4, 8), depth_per_site=(4.9, 6.9), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.61, 0.24, 0.08, 0.07),
        split=(0.12, 0.42), alias=(0.012, 0.07), sub=(0.012, 0.055), gap=(0.04, 0.15),
        anchor_prob=0.20, tmpl_mode="close_indel_or_snp", freq=(0.20, 0.80),
    ),
    # Group 10: High-substitution noisy basecalling on short close templates
    10: dict(
        n_range=(5, 9), depth_per_site=(4.6, 6.5), sample_w=(1.0, 1.0, 1.0, 1.0),
        k_probs=(0.22, 0.33, 0.20, 0.25),
        split=(0.03, 0.13), alias=(0.02, 0.10), sub=(0.105, 0.21), gap=(0.15, 0.38),
        anchor_prob=0.25, tmpl_mode="close_snp_short", freq=(0.20, 0.80),
    ),
    # Group 11: Parent-sparse / child-heavy pedigree imputation regime
    11: dict(
        n_range=(5, 9), depth_per_site=(4.3, 6.2), sample_w=(0.25, 0.25, 1.75, 1.75),
        k_probs=(0.28, 0.33, 0.18, 0.21),
        split=(0.08, 0.23), alias=(0.02, 0.09), sub=(0.015, 0.065), gap=(0.08, 0.24),
        anchor_prob=0.25, tmpl_mode="close_indel_or_snp", freq=(0.20, 0.80),
    ),
    # Group 12: Adversarial heterogeneous / mixed-pathology regime
    12: dict(
        n_range=(3, 14), depth_per_site=(4.6, 6.5), sample_w=(0.8, 1.2, 1.1, 0.9),
        k_probs=(0.20, 0.32, 0.21, 0.27),
        split=(0.01, 0.24), alias=(0.00, 0.16), sub=(0.00, 0.14), gap=(0.02, 0.40),
        anchor_prob=0.45, tmpl_mode="mixed_boundary", freq=(0.10, 0.90),
    ),
}


def generate_block(rng, cfg):
    n = rng.randint(*cfg["n_range"])
    freqs = [round(rng.uniform(*cfg["freq"]), 4) for _ in range(n)]
    tmpls = [make_templates(rng, cfg["tmpl_mode"]) for _ in range(n)]

    # True 4 parental paths A, B, C, D and transmission u, v
    paths = ["".join("1" if rng.random() < freqs[i] else "0" for i in range(n)) for _ in range(4)]
    u = rng.randrange(2)
    v = rng.randrange(2)

    def ind_haps(s):
        if s == 0: return paths[0], paths[1]
        if s == 1: return paths[2], paths[3]
        if s == 2: return paths[0], paths[2]
        return paths[u], paths[2 + v]

    # Target number of molecules m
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
        # Choose k and sites with last - first <= 2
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


def score_outputs(truths, group_ids, out_lines):
    assert len(out_lines) == len(truths), f"line count mismatch {len(out_lines)} vs {len(truths)}"
    # Accumulators per group: [gerr_num, gerr_den, gbrier_num, gbrier_den, path_num, path_den, cis_num, cis_den]
    stats = {g: [0.0] * 8 for g in list(range(1, 13)) + ["Pooled"]}

    for line, (n, t_paths, t_u, t_v), gid in zip(out_lines, truths, group_ids):
        toks = line.split()
        expected_toks = 6 + 12 * n + 2 * n * (n - 1)
        assert len(toks) == expected_toks, f"toks {len(toks)} != {expected_toks}"
        p_paths = toks[:4]
        pu, pv = int(toks[4]), int(toks[5])
        assert pu in (0, 1) and pv in (0, 1)
        probs = [float(x) for x in toks[6:]]
        g_probs = probs[:12 * n]
        c_probs = probs[12 * n:]

        t_inds = [
            (t_paths[0], t_paths[1]),
            (t_paths[2], t_paths[3]),
            (t_paths[0], t_paths[2]),
            (t_paths[t_u], t_paths[2 + t_v]),
        ]
        p_inds = [
            (p_paths[0], p_paths[1]),
            (p_paths[2], p_paths[3]),
            (p_paths[0], p_paths[2]),
            (p_paths[pu], p_paths[2 + pv]),
        ]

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
                g0, g1, g2 = g_probs[base], g_probs[base + 1], g_probs[base + 2]
                gbrier_n += (g0 - (1.0 if tg == 0 else 0.0)) ** 2
                gbrier_n += (g1 - (1.0 if tg == 1 else 0.0)) ** 2
                gbrier_n += (g2 - (1.0 if tg == 2 else 0.0)) ** 2
                d_same += (txi != pxi) + (tyi != pyi)
                d_swap += (txi != pyi) + (tyi != pxi)
                if tg == 1:
                    hets.append((i, txi))
            path_n += min(d_same, d_swap)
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

    res = {}
    for key, st in stats.items():
        res[key] = (
            st[0] / st[1],
            st[2] / st[3],
            st[4] / st[5],
            st[6] / st[7] if st[7] > 0 else 0.0,
        )
    return res


def main():
    per_group = int(sys.argv[1]) if len(sys.argv) > 1 else 250
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20260401
    solvers = sys.argv[3:] if len(sys.argv) > 3 else [
        "bayes_ref_ext.cpp",
        "bayes_viterbi_ext.cpp",
        "strong_order1_hmm_ext.cpp",
        "strong_2step_ext.cpp",
        "decoupled_static_ext.cpp",
    ]

    t0 = time.time()
    rng = random.Random(seed)
    blocks = []
    truths = []
    gids = []
    for g in range(1, 13):
        for _ in range(per_group):
            txt, tr = generate_block(rng, REGIMES[g])
            blocks.append(txt)
            truths.append(tr)
            gids.append(g)
    payload = "\n".join(blocks) + "\n"
    print(f"Generated {len(blocks)} blocks ({len(payload)/1e6:.2f} MB) in {time.time()-t0:.2f}s", flush=True)

    for sname in solvers:
        ws = tempfile.mkdtemp(prefix="bcal_")
        try:
            for fn in os.listdir("/src_env"):
                src = os.path.join("/src_env", fn)
                dst = os.path.join(ws, fn)
                if os.path.isdir(src): shutil.copytree(src, dst)
                else: shutil.copy2(src, dst)
            gpath = os.path.join(ws, "src/graph.cpp")
            orig = open(gpath).read()
            prefix = orig[:orig.index("// BEGIN EXTENSION") + len("// BEGIN EXTENSION")] + "\n"
            ext = open(os.path.join("/bctrl", sname)).read()
            open(gpath, "w").write(prefix + ext)
            subprocess.check_call(["./build.sh"], cwd=ws)
            ts = time.time()
            out = subprocess.check_output(["./caller"], input=payload, text=True, cwd=ws)
            dt = time.time() - ts
            lines = out.strip().splitlines()
            res = score_outputs(truths, gids, lines)
            print(f"\n=== {sname} (run={dt:.2f}s, out={len(out)/1e6:.2f} MB) ===")
            print(f"{'Grp':>6} {'GErr':>7} {'(hr%)':>6} {'GBrier':>7} {'(hr%)':>6} {'Path':>7} {'(hr%)':>6} {'Cis':>7} {'(hr%)':>6}  PASS")
            fail_groups = 0
            for key in ["Pooled"] + list(range(1, 13)):
                vals = res[key]
                lims = LIMITS[key]
                hrs = [(1.0 - v / l) * 100.0 for v, l in zip(vals, lims)]
                ok = all(v <= l for v, l in zip(vals, lims))
                if not ok:
                    fail_groups += 1
                print(f"{str(key):>6} "
                      f"{vals[0]:7.4f} {hrs[0]:+5.1f}% "
                      f"{vals[1]:7.4f} {hrs[1]:+5.1f}% "
                      f"{vals[2]:7.4f} {hrs[2]:+5.1f}% "
                      f"{vals[3]:7.4f} {hrs[3]:+5.1f}%  {'OK' if ok else 'FAIL'}")
            print(f"Total failing groups (incl Pooled): {fail_groups}", flush=True)
        finally:
            shutil.rmtree(ws, ignore_errors=True)


if __name__ == "__main__":
    main()
