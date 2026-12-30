"""Deterministic hidden workload generator for all 8 verification families."""
import math
import random
import numpy as np

# 12 cohorts x 24 patients across 6 distinct adversarial phylogenetic regimes
ACCEPTED_SEEDS = [
    [100003, 100006, 100021, 100026, 100028, 100031, 100032, 100036, 100039, 100055, 100062, 100064,
     100081, 100086, 100091, 100093, 100099, 100102, 100106, 100116, 100129, 100133, 100136, 100160],
    [200011, 200015, 200017, 200025, 200027, 200032, 200033, 200037, 200047, 200054, 200055, 200058,
     200061, 200070, 200071, 200077, 200079, 200087, 200093, 200094, 200101, 200108, 200111, 200116],
    [300018, 300128, 300373, 300433, 300480, 300653, 300780, 300864, 300932, 300963, 300975, 301019,
     301070, 301073, 301112, 301221, 301294, 301408, 301507, 301955, 302088, 302199, 302202, 302246],
    [400002, 400058, 400075, 400084, 400174, 400321, 400353, 400368, 400379, 400445, 400502, 400523,
     400610, 400623, 400627, 400696, 400775, 400781, 401063, 401075, 401120, 401222, 401301, 401330],
    [500010, 500017, 500018, 500024, 500028, 500029, 500034, 500036, 500046, 500047, 500051, 500058,
     500060, 500062, 500070, 500071, 500079, 500083, 500085, 500086, 500090, 500091, 500093, 500098],
    [600005, 600007, 600009, 600016, 600017, 600021, 600023, 600027, 600035, 600037, 600038, 600042,
     600044, 600045, 600050, 600052, 600055, 600056, 600059, 600060, 600062, 600066, 600075, 600077],
    [700010, 700013, 700016, 700019, 700020, 700023, 700024, 700025, 700026, 700030, 700033, 700035,
     700040, 700041, 700044, 700045, 700046, 700047, 700052, 700055, 700059, 700061, 700063, 700065],
    [800008, 800009, 800013, 800015, 800018, 800024, 800026, 800029, 800034, 800036, 800044, 800046,
     800063, 800075, 800080, 800086, 800091, 800093, 800101, 800106, 800108, 800109, 800110, 800118],
    [900003, 900007, 900011, 900016, 900036, 900042, 900046, 900047, 900061, 900062, 900066, 900078,
     900083, 900089, 900094, 900114, 900122, 900130, 900133, 900138, 900141, 900149, 900151, 900152],
    [1000001, 1000013, 1000020, 1000033, 1000039, 1000045, 1000052, 1000053, 1000059, 1000070, 1000071, 1000077,
     1000082, 1000088, 1000089, 1000090, 1000092, 1000098, 1000100, 1000103, 1000114, 1000119, 1000120, 1000124],
    [1100007, 1100017, 1100035, 1100055, 1100069, 1100070, 1100071, 1100093, 1100095, 1100134, 1100180, 1100181,
     1100184, 1100222, 1100228, 1100252, 1100270, 1100284, 1100288, 1100295, 1100316, 1100343, 1100366, 1100381],
    [1200007, 1200047, 1200067, 1200101, 1200120, 1200123, 1200124, 1200132, 1200152, 1200171, 1200182, 1200200,
     1200202, 1200272, 1200283, 1200284, 1200300, 1200307, 1200308, 1200313, 1200318, 1200319, 1200326, 1200343],
]

COHORT_FAMILIES = [
    "F1_organotropism_dissemination",
    "F1_organotropism_dissemination",
    "F2_ancestral_recurrence_cycles",
    "F2_ancestral_recurrence_cycles",
    "F3_polytomy_multimodal_cascades",
    "F3_polytomy_multimodal_cascades",
    "F4_polyclonal_parallel_waves",
    "F4_polyclonal_parallel_waves",
    "F5_scale_boundary_cutoff_stress",
    "F5_scale_boundary_cutoff_stress",
    "F6_simplex_calibration_extremes",
    "F6_simplex_calibration_extremes",
]


def _make_U_matrix(N, K, pairs, rng, boundary_mode=False):
    U = np.zeros((K, N + 1), dtype=np.float64)
    wit_by_site = [[] for _ in range(K)]
    for c, s in pairs:
        wit_by_site[s].append(c)
    for s in range(K):
        clones_present = wit_by_site[s]
        m = len(clones_present)
        normal = rng.uniform(0.04, 0.12)
        absent = [c for c in range(N) if c not in clones_present]
        noise_sum = 0.0
        if boundary_mode and absent:
            n_noise = min(len(absent), 2)
            chosen = rng.sample(absent, n_noise)
            for idx_c, c in enumerate(chosen):
                val = 0.05 if idx_c == 0 else 0.05 - 1e-9
                if normal + noise_sum + val + 0.055 * m <= 0.99:
                    U[s, c + 1] = val
                    noise_sum += val
        elif absent and rng.random() < 0.35:
            c = rng.choice(absent)
            val = round(rng.uniform(0.005, 0.045), 4)
            if normal + val + 0.055 * m <= 0.99:
                U[s, c + 1] = val
                noise_sum += val
        rem = 1.0 - normal - noise_sum
        if boundary_mode and m >= 2 and rng.random() < 0.6:
            c0 = clones_present[0]
            U[s, c0 + 1] = 0.05 + 1e-9
            rem_left = rem - (0.05 + 1e-9)
            rest = clones_present[1:]
            base = 0.052 * len(rest)
            extra = max(0.0, rem_left - base)
            w = [rng.uniform(0.2, 1.5) for _ in rest]
            sw = sum(w)
            for c, wi in zip(rest, w):
                U[s, c + 1] = 0.052 + extra * (wi / sw)
        else:
            base = 0.052 * m
            extra = max(0.0, rem - base)
            w = [rng.uniform(0.2, 1.5) for _ in clones_present]
            sw = sum(w)
            for c, wi in zip(clones_present, w):
                U[s, c + 1] = 0.052 + extra * (wi / sw)
        U[s, 0] = normal
    return U


def _trim_pairs(pairs, leaves, max_w):
    pairs = set(pairs)
    while len(pairs) > max_w:
        scnt = {}
        ccnt = {}
        for c, s in pairs:
            scnt[s] = scnt.get(s, 0) + 1
            ccnt[c] = ccnt.get(c, 0) + 1
        cand = [p for p in pairs if scnt[p[1]] > 1 and (p[0] not in leaves or ccnt[p[0]] > 1)]
        if not cand:
            break
        pairs.remove(cand[len(cand) // 2])
    return sorted(pairs)


def gen_tree_from_seed(c_idx, seed):
    rng = random.Random(seed)
    regime = c_idx // 2
    sub_c = c_idx % 2

    if regime == 0:
        K = rng.randint(5, 7)
        N = rng.randint(16, 22)
        parent = [-1]
        for i in range(1, N):
            if i <= 3:
                parent.append(0)
            else:
                parent.append(rng.randint(max(0, i - 5), i - 1))
        leaves = set(range(N)) - set(parent[1:])
        pairs = set()
        for u in range(1, N):
            if u not in leaves and parent[u] == 0:
                pairs.add((u, 1))
            elif u in leaves:
                pairs.add((u, rng.randint(2, K - 1)))
                if rng.random() < 0.25:
                    pairs.add((u, rng.randrange(K)))
            elif rng.random() < 0.13:
                pairs.add((u, rng.randrange(K)))
        present_sites = {s for _, s in pairs}
        for s in range(K):
            if s not in present_sites:
                pairs.add((rng.choice(sorted(leaves)), s))
        pairs = _trim_pairs(pairs, leaves, 25)
        if sub_c == 0:
            raw_o = [0.004] + [rng.uniform(0.6, 1.4) for _ in range(K - 2)]
            snv = [0] + [rng.choice([1, 2, 3]) if parent[i] > 0 else rng.choice([10, 20, 40]) for i in range(1, N)]
        else:
            raw_o = [0.015] + [math.exp(rng.uniform(-1.5, 1.5)) for _ in range(K - 2)]
            snv = [0] + [rng.choice([1, 4, 12, 35]) for _ in range(1, N)]
        tot_o = sum(raw_o)
        O = [0.0] + [x / tot_o for x in raw_o]
        U = _make_U_matrix(N, K, pairs, rng)

    elif regime == 1:
        K = rng.randint(5, 6)
        N = rng.randint(16, 22)
        backbone_len = rng.randint(7, 11)
        parent = [-1] + list(range(backbone_len - 1))
        for i in range(backbone_len, N):
            parent.append(rng.randint(1, i - 1))
        leaves = set(range(N)) - set(parent[1:])
        pairs = set()
        s_alt = rng.sample(range(1, K), 2)
        cycle = [0, s_alt[0], 0, s_alt[0], s_alt[1], 0, s_alt[0]]
        for idx_b in range(backbone_len):
            sc = cycle[idx_b % len(cycle)]
            if idx_b in leaves or rng.random() < 0.60:
                pairs.add((idx_b, sc))
        for i in range(backbone_len, N):
            if i in leaves or rng.random() < 0.18:
                pairs.add((i, rng.randrange(K)))
        present_sites = {s for _, s in pairs}
        for s in range(K):
            if s not in present_sites:
                pairs.add((rng.choice(sorted(leaves)), s))
        pairs = _trim_pairs(pairs, leaves, 25)
        snv = [0] + [rng.randint(1, 50) for _ in range(1, N)]
        raw_o = [rng.uniform(0.1, 1.5) for _ in range(K - 1)]
        tot_o = sum(raw_o)
        O = [0.0] + [x / tot_o for x in raw_o]
        U = _make_U_matrix(N, K, pairs, rng)

    elif regime == 2:
        K = rng.randint(6, 7)
        N = rng.randint(17, 23)
        parent = [-1]
        for i in range(1, N):
            if i <= 4:
                parent.append(0)
            elif i <= 11:
                parent.append(rng.choice([0, 1, 2, 3, 4]))
            else:
                parent.append(rng.randint(1, i - 1))
        leaves = set(range(N)) - set(parent[1:])
        pairs = set()
        for idx_l, lf in enumerate(sorted(leaves)):
            pairs.add((lf, idx_l % K))
            if rng.random() < 0.18:
                pairs.add((lf, rng.randrange(K)))
        for u in range(N):
            if u not in leaves and rng.random() < 0.10:
                pairs.add((u, rng.randrange(K)))
        present_sites = {s for _, s in pairs}
        for s in range(K):
            if s not in present_sites:
                pairs.add((rng.choice(sorted(leaves)), s))
        pairs = _trim_pairs(pairs, leaves, 25)
        snv = [0] + [rng.randint(2, 30) for _ in range(1, N)]
        raw_o = [rng.uniform(0.25, 1.3) for _ in range(K - 1)]
        tot_o = sum(raw_o)
        O = [0.0] + [x / tot_o for x in raw_o]
        U = _make_U_matrix(N, K, pairs, rng)

    elif regime == 3:
        K = rng.randint(6, 7)
        N = rng.randint(17, 23)
        parent = [-1]
        n_branches = rng.choice([2, 3])
        for _ in range(n_branches):
            parent.append(0)
        branch_nodes = [[r] for r in range(1, 1 + n_branches)]
        for i in range(1 + n_branches, N):
            b = i % n_branches
            parent.append(rng.choice(branch_nodes[b]))
            branch_nodes[b].append(i)
        leaves = set(range(N)) - set(parent[1:])
        pairs = set()
        shared_sites = rng.sample(range(1, K), min(4, K - 1))
        for b in range(n_branches):
            b_leaves = [u for u in branch_nodes[b] if u in leaves]
            for j, lf in enumerate(b_leaves):
                pairs.add((lf, shared_sites[j % len(shared_sites)]))
                if rng.random() < 0.25:
                    pairs.add((lf, rng.randrange(K)))
            for u in branch_nodes[b]:
                if u not in leaves and rng.random() < 0.14:
                    pairs.add((u, rng.choice([0] + shared_sites)))
        present_sites = {s for _, s in pairs}
        for s in range(K):
            if s not in present_sites:
                pairs.add((rng.choice(sorted(leaves)), s))
        pairs = _trim_pairs(pairs, leaves, 26)
        snv = [0] + [rng.randint(1, 45) for _ in range(1, N)]
        raw_o = [rng.uniform(0.15, 1.5) for _ in range(K - 1)]
        tot_o = sum(raw_o)
        O = [0.0] + [x / tot_o for x in raw_o]
        U = _make_U_matrix(N, K, pairs, rng)

    elif regime == 4:
        sub = rng.choice(["large_N", "max_K", "min_K", "extreme_snv"])
        if sub == "large_N":
            K = rng.randint(5, 6)
            N = rng.randint(25, 30)
        elif sub == "max_K":
            K = 7
            N = rng.randint(17, 22)
        elif sub == "min_K":
            K = 2
            N = rng.randint(16, 26)
        else:
            K = rng.randint(5, 7)
            N = rng.randint(17, 23)
        parent = [-1]
        for i in range(1, N):
            parent.append(rng.randint(max(0, i - 3), i - 1))
        leaves = set(range(N)) - set(parent[1:])
        while len(leaves) > 20:
            parent = [-1]
            for i in range(1, N):
                parent.append(rng.randint(max(0, i - 2), i - 1))
            leaves = set(range(N)) - set(parent[1:])
        latent = [0] * N
        for i in range(1, N):
            if rng.random() < (0.28 if N >= 25 else 0.45):
                latent[i] = rng.randrange(K)
            else:
                latent[i] = latent[parent[i]]
        pairs = set()
        for lf in leaves:
            pairs.add((lf, latent[lf]))
        internals = [u for u in range(N) if u not in leaves]
        rng.shuffle(internals)
        for u in internals:
            if len(pairs) >= 26:
                break
            if rng.random() < (0.40 if N >= 25 else 0.16):
                pairs.add((u, latent[u]))
        present_sites = {s for _, s in pairs}
        for s in range(K):
            if s not in present_sites:
                pairs.add((rng.choice(sorted(leaves)), s))
        pairs = _trim_pairs(pairs, leaves, 28)
        if sub == "extreme_snv":
            snv = [0] + [rng.choice([1, 2, 5, 50, 500, 3000]) for _ in range(1, N)]
            raw_o = [0.002] + [rng.uniform(0.2, 2.0) for _ in range(K - 2)]
        else:
            snv = [0] + [rng.randint(1, 100) for _ in range(1, N)]
            raw_o = [rng.uniform(0.05, 1.5) for _ in range(K - 1)]
        tot_o = sum(raw_o)
        O = [0.0] + [x / tot_o for x in raw_o]
        U = _make_U_matrix(N, K, pairs, rng, boundary_mode=True)

    else:
        K = rng.randint(6, 7)
        N = rng.randint(16, 22)
        parent = [-1]
        for i in range(1, N):
            parent.append(rng.randint(max(0, i - 4), i - 1))
        leaves = set(range(N)) - set(parent[1:])
        pairs = set()
        for idx_l, lf in enumerate(sorted(leaves)):
            pairs.add((lf, idx_l % K))
            if rng.random() < 0.22:
                pairs.add((lf, rng.randrange(K)))
        for u in range(N):
            if u not in leaves and rng.random() < 0.13:
                pairs.add((u, rng.randrange(K)))
        present_sites = {s for _, s in pairs}
        for s in range(K):
            if s not in present_sites:
                pairs.add((rng.choice(sorted(leaves)), s))
        pairs = _trim_pairs(pairs, leaves, 25)
        if sub_c == 0:
            raw_o = [0.003, 0.005] + [rng.uniform(0.5, 1.5) for _ in range(K - 3)]
            snv = [0] + [1 if parent[i] > 0 else rng.choice([25, 60, 120]) for i in range(1, N)]
        else:
            raw_o = [rng.uniform(0.7, 1.3) for _ in range(K - 1)]
            snv = [0] + [rng.choice([40, 80, 160]) if parent[i] > 0 else 1 for i in range(1, N)]
        tot_o = sum(raw_o)
        O = [0.0] + [x / tot_o for x in raw_o]
        U = _make_U_matrix(N, K, pairs, rng)

    return dict(parent=parent, snv=snv, U=U.tolist(), O=O)


def generate_scored_cohorts():
    return [[gen_tree_from_seed(c_idx, s) for s in ACCEPTED_SEEDS[c_idx]] for c_idx in range(12)]


def generate_boundary_cohorts():
    # Minimal boundary case: P=1, N=2, K=2, W=2
    b1 = dict(parent=[-1, 0], snv=[0, 5], U=[[0.2, 0.8, 0.0], [0.1, 0.0, 0.9]], O=[0.0, 1.0])

    # Maximal boundary case: N=30, K=7, W=28, exact U=0.05 / 0.05-1e-12 / 0.05+1e-12
    parent = [-1] + [i - 1 if i < 6 else (i - 1 if i % 3 != 0 else (i // 3)) for i in range(1, 30)]
    leaves = sorted(set(range(30)) - set(parent[1:]))
    rng = random.Random(300728)
    site_of = [0] * 30
    for i in range(1, 30):
        if i in (3, 7, 11, 15, 19, 23):
            site_of[i] = [1, 2, 3, 4, 5, 6][(i - 3) // 4]
        else:
            site_of[i] = site_of[parent[i]]
    pairs = set()
    for lf in leaves:
        pairs.add((lf, site_of[lf]))
    for u in range(30):
        if len(pairs) >= 28:
            break
        if u not in leaves:
            pairs.add((u, site_of[u]))
    U = _make_U_matrix(30, 7, sorted(pairs), rng, boundary_mode=False)
    for s in range(7):
        absents = [c for c in range(30) if U[s, c + 1] == 0.0]
        if absents:
            U[s, absents[0] + 1] = 0.05 if s % 2 == 0 else (0.05 - 1e-12)
    U[0, sorted(p[0] for p in pairs if p[1] == 0)[0] + 1] = 0.05 + 1e-12
    snv = [0] + [rng.randint(1, 50) for _ in range(1, 30)]
    O = [0.0, 0.30, 0.25, 0.20, 0.12, 0.08, 0.05]
    b2 = dict(parent=parent, snv=snv, U=U.tolist(), O=O)

    return [
        ("boundary_min_P1_N2_K2", [b1]),
        ("boundary_max_P2_N30_K7_W28", [b1, b2]),
    ]


def generate_recurrence_audits():
    """8 adversarial topologies testing vertex_labeling_util.temporal(A, V) up to B=96."""
    rng = random.Random(2026999)
    audits = []

    # 1. Deep chain with repeated return-to-primary cycles (N=10, K=3)
    p1 = [-1] + list(range(9))
    U1 = _make_U_matrix(10, 3, [(0, 0), (9, 1), (9, 2)], rng)
    a1 = dict(parent=p1, snv=[0] + [3] * 9, U=U1.tolist(), O=[0.0, 0.5, 0.5])
    z1 = [
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        [0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 2, 2, 1, 1, 2, 2, 0],
        [0, 2, 0, 2, 1, 2, 0, 2, 1, 2],
    ]
    audits.append(("rec_chain_cycles", a1, z1))

    # 2. Branching multi-match (earlier edge has 3 separate later matches -> count ONCE!)
    # 0 -> 1 -> {2 -> 3, 4 -> 5, 6 -> 7}
    p2 = [-1, 0, 1, 2, 1, 4, 1, 6]
    U2 = _make_U_matrix(8, 3, [(0, 0), (3, 1), (5, 1), (7, 2)], rng)
    a2 = dict(parent=p2, snv=[0] + [2] * 7, U=U2.tolist(), O=[0.0, 0.6, 0.4])
    z2 = [
        [0, 1, 0, 1, 0, 1, 0, 1],  # (0,1) at edge (0,1) matched by (2,3), (4,5), (6,7) -> rec = 1!
        [0, 1, 0, 0, 0, 0, 0, 0],  # (0,1) at edge (0,1) matched by witness (3,w1) and (5,w1) -> rec = 1!
        [0, 2, 0, 2, 0, 2, 0, 2],
        [0, 1, 2, 1, 2, 1, 2, 1],
    ]
    audits.append(("rec_branch_count_once", a2, z2))

    # 3. Parallel incomparable subtrees with identical routes (MUST be 0 recurrence!)
    # 0 -> {1->2->3, 4->5->6, 7->8->9, 10->11->12}
    p3 = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11]
    U3 = _make_U_matrix(13, 4, [(0, 0), (3, 2), (6, 2), (9, 3), (12, 3)], rng)
    a3 = dict(parent=p3, snv=[0] + [4] * 12, U=U3.tolist(), O=[0.0, 0.4, 0.3, 0.3])
    z3 = [
        [0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3],  # identical routes across 4 incomparable branches -> 0!
        [0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1],  # 1 recurrence inside EACH of 4 branches -> 4!
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # all-primary -> 0!
    ]
    audits.append(("rec_parallel_incomparable", a3, z3))

    # 4. Witness-induced recurrence (earlier clone edge matched ONLY by descendant witness leaf)
    p4 = [-1, 0, 1, 2, 3]
    U4 = _make_U_matrix(5, 3, [(0, 0), (4, 1), (4, 2)], rng)
    a4 = dict(parent=p4, snv=[0, 2, 3, 4, 5], U=U4.tolist(), O=[0.0, 0.5, 0.5])
    z4 = [
        [0, 1, 2, 0, 0],  # edge (0,1) has route (0,1); witness (4, site 1) has route (0,1) -> rec = 1!
        [0, 2, 1, 0, 0],  # edge (0,2) matched by witness (4, site 2) -> rec = 1!
        [0, 1, 2, 1, 2],  # (1,2) at (1,2) matched by (3,4) -> rec = 1!
        [0, 1, 1, 1, 1],  # no recurrence -> 0
    ]
    audits.append(("rec_witness_triggered", a4, z4))

    # 5. Intervening sites arbitrary path length (K=6, N=11)
    p5 = [-1] + list(range(10))
    U5 = _make_U_matrix(11, 6, [(0, 0), (10, 1), (10, 2), (10, 3), (10, 4), (10, 5)], rng)
    a5 = dict(parent=p5, snv=[0] + [2] * 10, U=U5.tolist(), O=[0.0, 0.2, 0.2, 0.2, 0.2, 0.2])
    z5 = [
        [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4],  # (0,1), (1,2), (2,3), (3,4) ALL recur across 5 intervening sites!
        [0, 5, 4, 3, 2, 1, 0, 5, 4, 3, 2],
        [0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1],  # reversed routes -> 0 clone recurrences!
    ]
    audits.append(("rec_intervening_sites", a5, z5))

    # 6. Multifurcation with full B=96 random non-parsimonious valid labelings (N=16, K=6)
    p6 = [-1, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 5, 8, 12]
    leaves6 = sorted(set(range(16)) - set(p6[1:]))
    pairs6 = [(lf, i % 6) for i, lf in enumerate(leaves6)] + [(0, 0), (1, 2), (2, 4), (5, 1)]
    pairs6 = sorted(set(pairs6))
    U6 = _make_U_matrix(16, 6, pairs6, rng)
    a6 = dict(parent=p6, snv=[0] + [rng.randint(1, 20) for _ in range(15)],
              U=U6.tolist(), O=[0.0, 0.25, 0.25, 0.2, 0.15, 0.15])
    z6 = [[0] + [rng.randrange(6) for _ in range(15)] for _ in range(96)]
    audits.append(("rec_multifurcation_B96", a6, z6))

    # 7. Single-item batch (B=1) check
    z7 = [[0, 1, 0, 1, 2, 1, 0, 1]]
    audits.append(("rec_single_B1", a2, z7))

    # 8. Maximal dimension N=30, K=7, W=28 with B=96 random non-parsimonious valid labelings
    b2 = generate_boundary_cohorts()[1][1][1]
    z8 = [[0] + [rng.randrange(7) for _ in range(29)] for _ in range(96)]
    audits.append(("rec_max_scale_N30_K7_W28_B96", b2, z8))

    return audits
