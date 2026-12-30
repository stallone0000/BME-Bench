"""Independent hidden assay suite generator strictly faithful to CONTRACT.md."""
from dataclasses import dataclass, replace
import numpy as np

BASE_SEED = 126390481

REGIME_ORDER = [
    "Skew",
    "Sibships",
    "Coincidence",
    "Compound",
]

DISCOVERY_MIN_RECALL = 0.80
DISCOVERY_MIN_ARI = 0.83

CAPS = {
    "Skew":        {"dosage": 0.178, "singlet": 0.225, "escape": 0.491, "doublet": 2.52, "pair": 0.577},
    "Sibships":    {"dosage": 0.158, "singlet": 0.223, "escape": 0.451, "doublet": 2.17, "pair": 0.528},
    "Coincidence": {"dosage": 0.170, "singlet": 0.238, "escape": 0.490, "doublet": 2.42, "pair": 0.573},
    "Expression":  {"dosage": 0.175, "singlet": 0.181, "escape": 0.437, "doublet": 2.01, "pair": 0.474},
    "Background":  {"dosage": 0.162, "singlet": 0.216, "escape": 0.473, "doublet": 2.13, "pair": 0.495},
    "Compound":    {"dosage": 0.176, "singlet": 0.230, "escape": 0.470, "doublet": 2.49, "pair": 0.596},
    "Pooled":      {"dosage": 0.170, "singlet": 0.219, "escape": 0.467, "doublet": 2.29, "pair": 0.540},
}


@dataclass(frozen=True)
class ExperimentSpec:
    exp_id: str
    regime: str
    seed: int
    k: int
    l: int
    n: int
    m: int
    rho: float
    rate: float
    lane_bursts: tuple
    lane_minors: tuple
    lane_priors: tuple
    disc_cov_prob: float
    read_cov_prob: float
    mean_pos_extra: float
    het_mode: str
    amb_mode: str
    ped_mode: str
    skew_mode: str
    n_modules: int
    mod_strength: float
    block_bias: float


def build_experiment_specs():
    """Cross four stresses with two sets of three capture designs each."""
    designs = [
        # --- Skew (3): severe donor abundance skew + moderate-high discovery doublet rate ---
        ExperimentSpec(
            exp_id="skew_0", regime="Skew", seed=101,
            k=20, l=1088, n=1820, m=800, rho=0.085, rate=0.15,
            lane_bursts=(0.35, 0.41, 0.38, 0.44),
            lane_minors=(0.22, 0.20, 0.23, 0.21),
            lane_priors=(0.26, 0.29, 0.27, 0.31),
            disc_cov_prob=0.145, read_cov_prob=0.132, mean_pos_extra=0.28,
            het_mode="moderate", amb_mode="abundant", ped_mode="unrelated",
            skew_mode="severe", n_modules=4, mod_strength=0.45, block_bias=0.08,
        ),
        ExperimentSpec(
            exp_id="skew_1", regime="Skew", seed=102,
            k=22, l=1152, n=2040, m=840, rho=0.095, rate=0.17,
            lane_bursts=(0.40, 0.36, 0.45, 0.39),
            lane_minors=(0.21, 0.23, 0.20, 0.22),
            lane_priors=(0.28, 0.25, 0.30, 0.28),
            disc_cov_prob=0.145, read_cov_prob=0.134, mean_pos_extra=0.29,
            het_mode="moderate", amb_mode="abundant", ped_mode="unrelated",
            skew_mode="severe", n_modules=5, mod_strength=0.42, block_bias=-0.06,
        ),
        ExperimentSpec(
            exp_id="skew_2", regime="Skew", seed=103,
            k=24, l=1216, n=2240, m=880, rho=0.090, rate=0.18,
            lane_bursts=(0.38, 0.43, 0.37, 0.42),
            lane_minors=(0.22, 0.21, 0.23, 0.20),
            lane_priors=(0.27, 0.30, 0.29, 0.26),
            disc_cov_prob=0.148, read_cov_prob=0.135, mean_pos_extra=0.28,
            het_mode="moderate", amb_mode="abundant", ped_mode="unrelated",
            skew_mode="severe", n_modules=4, mod_strength=0.48, block_bias=0.05,
        ),

        # --- Sibships (3): dense Mendelian relatedness (parent-child & full/half sibships) ---
        ExperimentSpec(
            exp_id="sibships_0", regime="Sibships", seed=201,
            k=18, l=1056, n=1680, m=780, rho=0.075, rate=0.12,
            lane_bursts=(0.33, 0.39, 0.35, 0.41),
            lane_minors=(0.23, 0.21, 0.24, 0.22),
            lane_priors=(0.25, 0.28, 0.26, 0.29),
            disc_cov_prob=0.148, read_cov_prob=0.140, mean_pos_extra=0.28,
            het_mode="moderate", amb_mode="balanced", ped_mode="sibships_dense",
            skew_mode="mild", n_modules=4, mod_strength=0.40, block_bias=0.05,
        ),
        ExperimentSpec(
            exp_id="sibships_1", regime="Sibships", seed=202,
            k=20, l=1120, n=1860, m=820, rho=0.085, rate=0.14,
            lane_bursts=(0.36, 0.32, 0.40, 0.37),
            lane_minors=(0.22, 0.24, 0.21, 0.23),
            lane_priors=(0.27, 0.24, 0.29, 0.27),
            disc_cov_prob=0.148, read_cov_prob=0.142, mean_pos_extra=0.28,
            het_mode="moderate", amb_mode="balanced", ped_mode="sibships_dense",
            skew_mode="mild", n_modules=4, mod_strength=0.44, block_bias=-0.07,
        ),
        ExperimentSpec(
            exp_id="sibships_2", regime="Sibships", seed=203,
            k=22, l=1184, n=2020, m=860, rho=0.080, rate=0.15,
            lane_bursts=(0.34, 0.38, 0.42, 0.35),
            lane_minors=(0.23, 0.22, 0.21, 0.24),
            lane_priors=(0.26, 0.28, 0.30, 0.25),
            disc_cov_prob=0.150, read_cov_prob=0.144, mean_pos_extra=0.29,
            het_mode="moderate", amb_mode="balanced", ped_mode="sibships_dense",
            skew_mode="mild", n_modules=5, mod_strength=0.42, block_bias=0.04,
        ),

        # --- Coincidence (3): strong burst read coincidence + elevated multi-read depth & prior ---
        ExperimentSpec(
            exp_id="coincidence_0", regime="Coincidence", seed=301,
            k=18, l=1056, n=1640, m=780, rho=0.085, rate=0.12,
            lane_bursts=(0.56, 0.62, 0.59, 0.64),
            lane_minors=(0.20, 0.22, 0.19, 0.21),
            lane_priors=(0.30, 0.34, 0.31, 0.35),
            disc_cov_prob=0.142, read_cov_prob=0.138, mean_pos_extra=0.42,
            het_mode="moderate", amb_mode="balanced", ped_mode="unrelated",
            skew_mode="mild", n_modules=4, mod_strength=0.45, block_bias=-0.05,
        ),
        ExperimentSpec(
            exp_id="coincidence_1", regime="Coincidence", seed=302,
            k=20, l=1120, n=1820, m=820, rho=0.095, rate=0.14,
            lane_bursts=(0.60, 0.57, 0.65, 0.58),
            lane_minors=(0.21, 0.19, 0.22, 0.20),
            lane_priors=(0.32, 0.30, 0.35, 0.33),
            disc_cov_prob=0.142, read_cov_prob=0.142, mean_pos_extra=0.44,
            het_mode="moderate", amb_mode="balanced", ped_mode="unrelated",
            skew_mode="mild", n_modules=4, mod_strength=0.45, block_bias=0.06,
        ),
        ExperimentSpec(
            exp_id="coincidence_2", regime="Coincidence", seed=303,
            k=22, l=1152, n=1960, m=840, rho=0.090, rate=0.15,
            lane_bursts=(0.58, 0.64, 0.61, 0.56),
            lane_minors=(0.20, 0.21, 0.22, 0.19),
            lane_priors=(0.31, 0.35, 0.32, 0.34),
            disc_cov_prob=0.144, read_cov_prob=0.142, mean_pos_extra=0.43,
            het_mode="moderate", amb_mode="balanced", ped_mode="unrelated",
            skew_mode="mild", n_modules=5, mod_strength=0.46, block_bias=-0.04,
        ),

        # --- Expression (3): extreme opposing allelic bias + strong expression-module coverage ---
        ExperimentSpec(
            exp_id="expression_0", regime="Expression", seed=401,
            k=18, l=1056, n=1620, m=720, rho=0.065, rate=0.10,
            lane_bursts=(0.32, 0.38, 0.34, 0.40),
            lane_minors=(0.21, 0.23, 0.20, 0.22),
            lane_priors=(0.24, 0.27, 0.25, 0.28),
            disc_cov_prob=0.140, read_cov_prob=0.114, mean_pos_extra=0.28,
            het_mode="extreme", amb_mode="balanced", ped_mode="unrelated",
            skew_mode="mild", n_modules=5, mod_strength=0.68, block_bias=0.10,
        ),
        ExperimentSpec(
            exp_id="expression_1", regime="Expression", seed=402,
            k=20, l=1120, n=1780, m=760, rho=0.075, rate=0.12,
            lane_bursts=(0.35, 0.30, 0.41, 0.36),
            lane_minors=(0.22, 0.20, 0.23, 0.21),
            lane_priors=(0.26, 0.23, 0.28, 0.25),
            disc_cov_prob=0.142, read_cov_prob=0.116, mean_pos_extra=0.28,
            het_mode="extreme", amb_mode="balanced", ped_mode="unrelated",
            skew_mode="mild", n_modules=6, mod_strength=0.70, block_bias=-0.10,
        ),
        ExperimentSpec(
            exp_id="expression_2", regime="Expression", seed=403,
            k=22, l=1184, n=1920, m=780, rho=0.070, rate=0.13,
            lane_bursts=(0.33, 0.39, 0.35, 0.37),
            lane_minors=(0.21, 0.22, 0.20, 0.23),
            lane_priors=(0.25, 0.28, 0.26, 0.27),
            disc_cov_prob=0.142, read_cov_prob=0.118, mean_pos_extra=0.29,
            het_mode="extreme", amb_mode="balanced", ped_mode="unrelated",
            skew_mode="mild", n_modules=5, mod_strength=0.66, block_bias=0.08,
        ),

        # --- Background (3): high ambient rho (0.13-0.15) + shifted ambient + high discovery rate ---
        ExperimentSpec(
            exp_id="background_0", regime="Background", seed=501,
            k=18, l=1088, n=1760, m=820, rho=0.135, rate=0.18,
            lane_bursts=(0.32, 0.37, 0.34, 0.39),
            lane_minors=(0.22, 0.24, 0.21, 0.23),
            lane_priors=(0.26, 0.29, 0.28, 0.31),
            disc_cov_prob=0.155, read_cov_prob=0.162, mean_pos_extra=0.29,
            het_mode="moderate", amb_mode="shifted", ped_mode="unrelated",
            skew_mode="mild", n_modules=4, mod_strength=0.42, block_bias=-0.05,
        ),
        ExperimentSpec(
            exp_id="background_1", regime="Background", seed=502,
            k=20, l=1120, n=1940, m=860, rho=0.145, rate=0.20,
            lane_bursts=(0.35, 0.31, 0.38, 0.34),
            lane_minors=(0.23, 0.22, 0.24, 0.22),
            lane_priors=(0.28, 0.30, 0.27, 0.32),
            disc_cov_prob=0.158, read_cov_prob=0.166, mean_pos_extra=0.30,
            het_mode="moderate", amb_mode="shifted", ped_mode="unrelated",
            skew_mode="mild", n_modules=4, mod_strength=0.44, block_bias=0.06,
        ),
        ExperimentSpec(
            exp_id="background_2", regime="Background", seed=503,
            k=22, l=1184, n=2120, m=900, rho=0.150, rate=0.22,
            lane_bursts=(0.33, 0.38, 0.35, 0.36),
            lane_minors=(0.23, 0.24, 0.22, 0.23),
            lane_priors=(0.29, 0.27, 0.31, 0.28),
            disc_cov_prob=0.160, read_cov_prob=0.170, mean_pos_extra=0.30,
            het_mode="moderate", amb_mode="shifted", ped_mode="unrelated",
            skew_mode="mild", n_modules=5, mod_strength=0.45, block_bias=-0.06,
        ),

        # --- Compound (3): coupled multi-mechanism stress (skew + sibships + ASE + burst + ambient) ---
        ExperimentSpec(
            exp_id="compound_0", regime="Compound", seed=601,
            k=20, l=1088, n=1900, m=800, rho=0.115, rate=0.16,
            lane_bursts=(0.46, 0.54, 0.50, 0.56),
            lane_minors=(0.20, 0.22, 0.19, 0.21),
            lane_priors=(0.29, 0.32, 0.30, 0.33),
            disc_cov_prob=0.150, read_cov_prob=0.140, mean_pos_extra=0.36,
            het_mode="extreme", amb_mode="shifted", ped_mode="compound",
            skew_mode="moderate_skew", n_modules=5, mod_strength=0.56, block_bias=0.07,
        ),
        ExperimentSpec(
            exp_id="compound_1", regime="Compound", seed=602,
            k=22, l=1152, n=2080, m=840, rho=0.125, rate=0.18,
            lane_bursts=(0.50, 0.47, 0.58, 0.52),
            lane_minors=(0.21, 0.20, 0.22, 0.19),
            lane_priors=(0.30, 0.33, 0.31, 0.34),
            disc_cov_prob=0.152, read_cov_prob=0.144, mean_pos_extra=0.37,
            het_mode="extreme", amb_mode="shifted", ped_mode="compound",
            skew_mode="moderate_skew", n_modules=5, mod_strength=0.58, block_bias=-0.08,
        ),
        ExperimentSpec(
            exp_id="compound_2", regime="Compound", seed=603,
            k=24, l=1216, n=2260, m=880, rho=0.130, rate=0.19,
            lane_bursts=(0.48, 0.56, 0.52, 0.55),
            lane_minors=(0.21, 0.22, 0.20, 0.21),
            lane_priors=(0.31, 0.29, 0.34, 0.32),
            disc_cov_prob=0.154, read_cov_prob=0.146, mean_pos_extra=0.36,
            het_mode="extreme", amb_mode="shifted", ped_mode="compound",
            skew_mode="moderate_skew", n_modules=6, mod_strength=0.55, block_bias=0.06,
        ),
    ]

    # Each family has a primary series and a second independently seeded
    # series in which the same stress interacts with another mechanism.
    def series(name, start, offset, **kwargs):
        return [replace(x, regime=name, seed=x.seed+offset,
                        exp_id=name.lower()+"_"+str(i+3), **kwargs)
                for i,x in enumerate(designs[start:start+3])]

    return (designs[:3] + series("Skew",12,1000,skew_mode="severe")
            + designs[3:6] + series("Sibships",9,2000,ped_mode="sibships_dense")
            + designs[6:9] + series("Coincidence",12,3000,mean_pos_extra=.43,
                                     lane_bursts=(.64,.58,.62,.60))
            + designs[15:] + series("Compound",9,4000,skew_mode="moderate_skew",
                                     ped_mode="compound",amb_mode="shifted",
                                     lane_bursts=(.48,.56,.54,.50)))



def _make_pedigree_genotypes(rng, k, total_loci, freq, mode):
    """
    Generate outbred Mendelian diploid genotypes (k, total_loci) in {0, 1, 2}.
    Every donor has two independent marginal Bernoulli(freq[j]) chromosome copies,
    and loci segregate independently.
    """
    hap = np.zeros((k, 2, total_loci), dtype=np.uint8)
    idx = 0
    cols = np.arange(total_loci)

    def add_founders(count):
        nonlocal idx
        hap[idx:idx + count] = (rng.random((count, 2, total_loci)) < freq[None, None, :]).astype(np.uint8)
        idx += count

    def add_nuclear(n_parents, n_sibs):
        nonlocal idx
        p1 = (rng.random((2, total_loci)) < freq[None, :]).astype(np.uint8)
        p2 = (rng.random((2, total_loci)) < freq[None, :]).astype(np.uint8)
        if n_parents >= 1:
            hap[idx] = p1
            idx += 1
        if n_parents >= 2:
            hap[idx] = p2
            idx += 1
        for _ in range(n_sibs):
            hap[idx, 0] = p1[rng.integers(0, 2, size=total_loci), cols]
            hap[idx, 1] = p2[rng.integers(0, 2, size=total_loci), cols]
            idx += 1

    def add_halfsib(n_parents, n_sibs):
        nonlocal idx
        shared = (rng.random((2, total_loci)) < freq[None, :]).astype(np.uint8)
        if n_parents >= 1:
            hap[idx] = shared
            idx += 1
        for _ in range(n_sibs):
            other = (rng.random((2, total_loci)) < freq[None, :]).astype(np.uint8)
            hap[idx, 0] = shared[rng.integers(0, 2, size=total_loci), cols]
            hap[idx, 1] = other[rng.integers(0, 2, size=total_loci), cols]
            idx += 1

    if mode == "unrelated":
        add_founders(k)
    elif mode == "sibships_dense":
        # ~75-85% of donors in nuclear/parent-child/full-sib/half-sib families
        add_nuclear(2, 3)  # 5: 2 parents + 3 full sibs
        add_nuclear(1, 3)  # 4: 1 parent + 3 full sibs
        add_nuclear(0, 4)  # 4: 4 full sibs
        if k - idx >= 4:
            add_halfsib(1, 2)  # 3: parent + 2 half-sibs
        if k - idx >= 4:
            add_nuclear(0, 3)  # 3: 3 full sibs
        if k - idx > 0:
            add_founders(k - idx)
    elif mode == "compound":
        add_nuclear(1, 3)  # 4
        add_nuclear(0, 3)  # 3
        if k - idx >= 6:
            add_halfsib(1, 2)  # 3
        if k - idx > 0:
            add_founders(k - idx)
    else:
        raise ValueError(f"unknown ped_mode: {mode}")

    assert idx == k, f"pedigree filled {idx} != {k}"
    hap = hap[rng.permutation(k)]
    return (hap[:, 0, :] + hap[:, 1, :]).astype(np.int8)


def _sample_singlet_counts(rng, n_singlets, k, skew_mode, min_per_donor=26):
    """Allocate n_singlets across k donors with >= min_per_donor each."""
    rem = n_singlets - k * min_per_donor
    assert rem >= 0, f"n_singlets={n_singlets} < {k}*{min_per_donor}"
    if skew_mode == "severe":
        # ~30% rare donors near floor, ~30% medium, ~40% abundant (up to ~7-9x ratio)
        n_rare = max(4, k // 3)
        n_mid = max(3, k // 4)
        n_hi = k - n_rare - n_mid
        raw = np.concatenate([
            rng.uniform(0.02, 0.09, size=n_rare),
            rng.uniform(0.35, 0.70, size=n_mid),
            rng.uniform(1.80, 3.20, size=n_hi),
        ])
        raw = raw[rng.permutation(k)]
    elif skew_mode == "moderate_skew":
        n_rare = max(3, k // 4)
        n_hi = k - n_rare
        raw = np.concatenate([
            rng.uniform(0.08, 0.22, size=n_rare),
            rng.uniform(0.80, 2.20, size=n_hi),
        ])
        raw = raw[rng.permutation(k)]
    elif skew_mode == "mild":
        raw = rng.lognormal(0.0, 0.25, size=k)
    else:
        raw = np.ones(k, dtype=np.float64)

    probs = raw / raw.sum()
    extra = rng.multinomial(rem, probs)
    counts = np.full(k, min_per_donor, dtype=np.int64) + extra
    assert counts.sum() == n_singlets and counts.min() >= min_per_donor
    return counts


def _sample_depth(rng, n_rows, l_cols, cov_prob, mean_pos_extra,
                  min_cov, is_readout, n_modules=4, mod_strength=0.45,
                  block_bias=0.0):
    """
    Hurdle read-depth generator producing d in {0, 1, 2, 3, 4} varying by
    droplet, locus, expression module, panel block, and lane, strictly
    independent of donor, allelic state, and doublet status.
    """
    w = l_cols // 2
    cell_f = rng.lognormal(0.0, 0.30, size=n_rows)
    cell_f /= cell_f.mean()
    locus_f = rng.lognormal(0.0, 0.38, size=l_cols)
    locus_f /= locus_f.mean()

    block_f = np.ones(l_cols, dtype=np.float64)
    block_f[:w] *= np.exp(block_bias)
    block_f[w:] *= np.exp(-block_bias)

    cell_mod = rng.integers(0, n_modules, size=n_rows)
    locus_mod = rng.integers(0, n_modules, size=l_cols)
    mmat = np.full((n_modules, n_modules), 1.0 - mod_strength / max(n_modules - 1, 1))
    np.fill_diagonal(mmat, 1.0 + mod_strength)

    rate = cov_prob * cell_f[:, None] * (locus_f * block_f)[None, :] * mmat[cell_mod][:, locus_mod]
    p_cov = 1.0 - np.exp(-np.clip(rate, 1e-6, 20.0))
    covered = rng.random((n_rows, l_cols)) < p_cov

    q_extra = np.clip(mean_pos_extra * (0.7 + 0.3 * locus_f[None, :] * cell_f[:, None]), 0.05, 0.80)
    d = np.where(covered, 1 + rng.binomial(3, q_extra), 0).astype(np.uint8)

    if not is_readout:
        for i in range(n_rows):
            cov = np.flatnonzero(d[i] > 0)
            if len(cov) < min_cov:
                uncov = np.flatnonzero(d[i] == 0)
                add = rng.choice(uncov, size=min_cov - len(cov), replace=False)
                d[i, add] = 1
    else:
        for i in range(n_rows):
            for s, e in ((0, w), (w, l_cols)):
                cov = np.flatnonzero(d[i, s:e] > 0)
                if len(cov) < min_cov:
                    uncov = np.flatnonzero(d[i, s:e] == 0) + s
                    add = rng.choice(uncov, size=min_cov - len(cov), replace=False)
                    d[i, add] = 1
    return d


def _expressed_fraction(geno_rows, het_vec, states=None):
    """
    geno_rows: (rows, l) in {0, 1, 2}
    states: None (discovery -> het_vec) or (rows,) in {0, 1} (readout -> het_vec / 1-het_vec)
    """
    if states is None:
        het_eff = het_vec[None, :]
    else:
        het_eff = np.where(states[:, None] == 0, het_vec[None, :], 1.0 - het_vec[None, :])
    return np.where(geno_rows == 0, 0.0, np.where(geno_rows == 2, 1.0, het_eff))


def split_expression(rng, geno, het, singles, pairs, orient, minor):
    def draw(donors):
        return _expressed_fraction(geno[donors], het, rng.integers(0, 2, len(donors)))

    sing = draw(singles)
    a, b = draw(pairs[:, 0]), draw(pairs[:, 1])
    share = np.where(orient == 0, minor, 1-minor)[:, None]
    return (np.vstack((sing, share*a + (1-share)*b)),
            np.vstack((sing, (1-share)*a + share*b)))


def load_libraries(rng, primary, secondary):
    # A partial barcode is shared by five droplets. The sublibraries sort independently.
    src = rng.permutation(len(primary)).reshape(-1, 5)
    dst = rng.permuted(src, axis=1)
    identity = np.hstack((src, dst)).ravel()
    x = np.concatenate((primary[src], secondary[dst]), axis=1)
    return x.reshape(len(identity), -1), identity


class ExperimentSession:
    """Strictly online single-experiment generator (generates each lane only after prior commit)."""

    def __init__(self, spec: ExperimentSpec):
        self.spec = spec
        self.w = spec.l // 2
        assert spec.l == 2 * self.w
        assert 16 <= spec.k <= 24
        assert 1024 <= spec.l <= 1216
        assert 1500 <= spec.n <= 2300
        assert 640 <= spec.m <= 960
        assert 0.05 <= spec.rho <= 0.15
        assert 0.0 <= spec.rate <= 0.22

        ss = np.random.SeedSequence([BASE_SEED, spec.seed])
        children = ss.spawn(6)  # 0: globals+genotypes, 1: discovery, 2..5: lanes 1..4
        self._rng_global = np.random.default_rng(children[0])
        self._rng_disc = np.random.default_rng(children[1])
        self._rng_lanes = [np.random.default_rng(children[i]) for i in range(2, 6)]

        total_loci = 6 * self.w
        self.freq = self._rng_global.uniform(0.14, 0.86, size=total_loci).astype(np.float64)

        if spec.het_mode == "extreme":
            signs = self._rng_global.integers(0, 2, size=total_loci)
            mag = self._rng_global.uniform(0.07, 0.20, size=total_loci)
            self.het = np.where(signs == 0, mag, 1.0 - mag).astype(np.float64)
        else:
            self.het = self._rng_global.uniform(0.20, 0.80, size=total_loci).astype(np.float64)

        self.geno = _make_pedigree_genotypes(self._rng_global, spec.k, total_loci, self.freq, spec.ped_mode)
        self._singlet_counts = _sample_singlet_counts(
            self._rng_disc, spec.n - round(spec.n * spec.rate), spec.k, spec.skew_mode, min_per_donor=26
        )

        # Ambient ALT fraction before sequencing error, strictly in (0, 1)
        donor_dosage = self.geno.astype(np.float64) / 2.0
        if spec.amb_mode == "abundant":
            w_amb = self._singlet_counts.astype(np.float64)
            w_amb /= w_amb.sum()
            amb = 0.75 * (w_amb @ donor_dosage) + 0.25 * self._rng_global.uniform(0.10, 0.90, size=total_loci)
        elif spec.amb_mode == "shifted":
            w_amb = self._rng_global.dirichlet(np.full(spec.k, 0.25))
            amb = 0.45 * (w_amb @ donor_dosage) + 0.55 * self._rng_global.uniform(0.06, 0.94, size=total_loci)
        else:
            amb = donor_dosage.mean(axis=0) + self._rng_global.normal(0.0, 0.08, size=total_loci)
        self.ambient = np.clip(amb, 0.03, 0.97).astype(np.float64)

        self._committed_lane = -1  # -1 before discovery, 0 after discovery, 1..4 after lanes

    def build_discovery(self):
        """Generate panel 0 (A, B) discovery capture."""
        spec = self.spec
        rng = self._rng_disc
        k, l, n = spec.k, spec.l, spec.n
        n_doub = round(n * spec.rate)
        n_sing = n - n_doub

        g_panel = self.geno[:, :l]
        f_panel = self.freq[:l]
        h_panel = self.het[:l]
        a_panel = self.ambient[:l]

        d = _sample_depth(
            rng, n, l, spec.disc_cov_prob, spec.mean_pos_extra,
            min_cov=12, is_readout=False, n_modules=spec.n_modules,
            mod_strength=spec.mod_strength, block_bias=spec.block_bias,
        )

        sing_donors = np.repeat(np.arange(k, dtype=np.int64), self._singlet_counts)
        assert len(sing_donors) == n_sing

        # Discovery doublets: sampled sequentially by singlet abundance without replacement
        ab_probs = self._singlet_counts.astype(np.float64) / float(n_sing)
        doub_pairs = np.empty((n_doub, 2), dtype=np.int64)
        for idx in range(n_doub):
            a = int(rng.choice(k, p=ab_probs))
            p2 = ab_probs.copy()
            p2[a] = 0.0
            p2 /= p2.sum()
            b = int(rng.choice(k, p=p2))
            doub_pairs[idx, 0] = a
            doub_pairs[idx, 1] = b

        x = np.empty((n, l), dtype=np.float64)
        x[:n_sing] = _expressed_fraction(g_panel[sing_donors], h_panel, states=None)
        if n_doub > 0:
            x1 = _expressed_fraction(g_panel[doub_pairs[:, 0]], h_panel, states=None)
            x2 = _expressed_fraction(g_panel[doub_pairs[:, 1]], h_panel, states=None)
            x[n_sing:] = 0.5 * (x1 + x2)

        p_obs = 0.009 + 0.982 * ((1.0 - spec.rho) * x + spec.rho * a_panel[None, :])
        alt = rng.binomial(d, p_obs).astype(np.uint8)
        ref = (d - alt).astype(np.uint8)

        is_singlet = np.zeros(n, dtype=bool)
        is_singlet[:n_sing] = True
        true_donor = np.full(n, -1, dtype=np.int64)
        true_donor[:n_sing] = sing_donors

        # Random row order
        perm = rng.permutation(n)
        alt = np.ascontiguousarray(alt[perm], dtype=np.uint8)
        ref = np.ascontiguousarray(ref[perm], dtype=np.uint8)
        is_singlet = is_singlet[perm]
        true_donor = true_donor[perm]

        assert ((alt.astype(np.int32) + ref.astype(np.int32)) <= 4).all()
        assert ((alt + ref) > 0).sum(axis=1).min() >= 12

        data = {
            "alt": alt,
            "ref": ref,
            "k": int(k),
            "freq": f_panel.copy(),
            "het": h_panel.copy(),
            "ambient": a_panel.copy(),
            "rho": float(spec.rho),
            "rate": float(spec.rate),
        }
        self._committed_lane = 0
        return data, is_singlet, true_donor

    def generate_lane(self, lane_num, retained):
        """
        Generate readout lane `lane_num` in {1, 2, 3, 4} STRICTLY online
        after lane `lane_num - 1` has been committed.
        """
        assert lane_num == self._committed_lane + 1, (
            f"out-of-order online lane generation: requested {lane_num}, committed {self._committed_lane}"
        )
        assert 1 <= lane_num <= 4
        spec = self.spec
        rng = self._rng_lanes[lane_num - 1]
        k, l, m, w = spec.k, spec.l, spec.m, self.w

        burst = float(spec.lane_bursts[lane_num - 1])
        minor = float(spec.lane_minors[lane_num - 1])
        prior = float(spec.lane_priors[lane_num - 1])
        assert 0.25 <= burst <= 0.65
        assert 0.17 <= minor <= 0.27
        assert 0.20 <= prior <= 0.36

        start_col = lane_num * w
        end_col = start_col + l
        g_panel = self.geno[:, start_col:end_col]
        f_panel = self.freq[start_col:end_col]
        h_panel = self.het[start_col:end_col]
        a_panel = self.ambient[start_col:end_col]

        # Slight lane-to-lane coverage fluctuation
        lane_cov_scale = float(rng.uniform(0.95, 1.05))
        lane_block_bias = spec.block_bias * (1.0 if (lane_num % 2 == 1) else -1.0)
        d = _sample_depth(
            rng, m, l, spec.read_cov_prob * lane_cov_scale * 0.50, spec.mean_pos_extra,
            min_cov=12, is_readout=True, n_modules=spec.n_modules,
            mod_strength=spec.mod_strength, block_bias=lane_block_bias,
        )

        if lane_num > 1:
            keep = np.zeros(w, dtype=bool)
            keep[retained] = True
            assert keep.sum() == 2*w//3
            d[:, np.flatnonzero(~keep)] = 0
            for i in np.flatnonzero((d[:, :w] > 0).sum(1) < 12):
                missing = 12 - np.count_nonzero(d[i, :w])
                d[i, rng.choice(np.flatnonzero(keep & (d[i, :w] == 0)), missing, replace=False)] = 1
        assert m % 10 == 0
        droplets = m // 2
        m_doub = round(droplets * prior)
        m_sing = droplets - m_doub
        s_donors = rng.integers(0, k, size=m_sing, dtype=np.int64)
        all_pairs = np.array([(a, b) for a in range(k) for b in range(a + 1, k)], dtype=np.int64)
        d_pair_idx = rng.integers(0, len(all_pairs), size=m_doub, dtype=np.int64)
        d_pairs = all_pairs[d_pair_idx]
        d_orient = rng.integers(0, 2, size=m_doub)

        primary, secondary = split_expression(rng, g_panel, h_panel, s_donors, d_pairs, d_orient, minor)
        x, identity = load_libraries(rng, primary, secondary)
        b_read = spec.rho + 0.04
        p_obs = 0.009 + 0.982 * ((1.0 - b_read) * x + b_read * a_panel[None, :])
        is_burst = (rng.random((m, l)) < burst) & (d > 0)
        alt_indep = rng.binomial(d, p_obs).astype(np.uint8)
        alt_burst = (rng.random((m, l)) < p_obs).astype(np.uint8) * d
        alt = np.where(is_burst, alt_burst, alt_indep).astype(np.uint8)
        ref = (d - alt).astype(np.uint8)

        is_doublet = identity >= m_sing
        true_singlet_donor = np.full(m, -1, dtype=np.int64)
        true_singlet_donor[~is_doublet] = s_donors[identity[~is_doublet]]
        true_doublet_pair = np.full((m, 2), -1, dtype=np.int64)
        true_doublet_pair[is_doublet] = d_pairs[identity[is_doublet] - m_sing]

        assert ((alt.astype(np.int32) + ref.astype(np.int32)) <= 4).all()
        assert ((alt[:, :w] + ref[:, :w]) > 0).sum(axis=1).min() >= 12
        assert ((alt[:, w:] + ref[:, w:]) > 0).sum(axis=1).min() >= 12

        lane_data = {
            "alt": alt,
            "ref": ref,
            "k": int(k),
            "freq": f_panel.copy(),
            "het": h_panel.copy(),
            "ambient": a_panel.copy(),
            "rho": float(spec.rho),
            "rate": float(spec.rate),
            "burst": burst,
            "minor": minor,
            "prior": prior,
        }
        true_dosage = g_panel.astype(np.float64) / 2.0
        self._committed_lane = lane_num
        return lane_data, true_dosage, is_doublet, true_singlet_donor, true_doublet_pair


def build_validity_probes():
    """
    Build separate validity/determinism probes strictly per CONTRACT.md:
    K=6, L=160, N=180, M=120, >= 15 discovery singlets per donor.
    Includes zero-rate discovery, nonzero-rate discovery, and readout with zero counts.
    """
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 999001]))
    k, l, n, m = 6, 160, 180, 120
    w = l // 2
    total_loci = 3 * w
    freq = rng.uniform(0.18, 0.82, size=total_loci).astype(np.float64)
    het = rng.uniform(0.18, 0.82, size=total_loci).astype(np.float64)
    geno = _make_pedigree_genotypes(rng, k, total_loci, freq, "unrelated")
    ambient = np.clip(geno.mean(axis=0) / 2.0 + rng.normal(0.0, 0.06, size=total_loci), 0.05, 0.95).astype(np.float64)

    def make_disc(rate, rho, zero_right_cols=()):
        n_doub = round(n * rate)
        n_sing = n - n_doub
        counts = _sample_singlet_counts(rng, n_sing, k, "mild", min_per_donor=15)
        d = _sample_depth(rng, n, l, 0.22, 0.28, min_cov=12, is_readout=False, n_modules=3, mod_strength=0.3)
        for col in zero_right_cols:
            d[:, col] = 0
        # Re-ensure min 12 covered loci
        for i in range(n):
            cov = np.flatnonzero(d[i] > 0)
            if len(cov) < 12:
                avail = [j for j in range(l) if d[i, j] == 0 and j not in zero_right_cols]
                d[i, rng.choice(avail, size=12 - len(cov), replace=False)] = 1
        sing_donors = np.repeat(np.arange(k), counts)
        ab_p = counts / counts.sum()
        x = np.empty((n, l), dtype=np.float64)
        x[:n_sing] = _expressed_fraction(geno[sing_donors, :l], het[:l])
        for idx in range(n_doub):
            a = int(rng.choice(k, p=ab_p))
            p2 = ab_p.copy(); p2[a] = 0.0; p2 /= p2.sum()
            b = int(rng.choice(k, p=p2))
            x[n_sing + idx] = 0.5 * (
                _expressed_fraction(geno[a:a + 1, :l], het[:l])[0]
                + _expressed_fraction(geno[b:b + 1, :l], het[:l])[0]
            )
        p_obs = 0.009 + 0.982 * ((1.0 - rho) * x + rho * ambient[:l][None, :])
        alt = rng.binomial(d, p_obs).astype(np.uint8)
        ref = (d - alt).astype(np.uint8)
        perm = rng.permutation(n)
        return {
            "alt": np.ascontiguousarray(alt[perm], dtype=np.uint8),
            "ref": np.ascontiguousarray(ref[perm], dtype=np.uint8),
            "k": int(k),
            "freq": freq[:l].copy(),
            "het": het[:l].copy(),
            "ambient": ambient[:l].copy(),
            "rho": float(rho),
            "rate": float(rate),
        }

    # Make 4 columns in right half of discovery uncovered -> guarantees exact zeros in left half of readout!
    disc_zero = make_disc(rate=0.0, rho=0.08, zero_right_cols=(w + 3, w + 17, w + 41, w + 65))
    disc_nonzero = make_disc(rate=0.15, rho=0.11, zero_right_cols=())

    # Readout probe on blocks (B, C)
    burst, minor, prior, rho_r = 0.42, 0.22, 0.25, 0.08
    d_r = _sample_depth(rng, m, l, 0.24, 0.30, min_cov=12, is_readout=True, n_modules=3, mod_strength=0.35)
    m_doub = round(m // 2 * prior)
    m_sing = m // 2 - m_doub
    g_r = geno[:, w:w + l]
    f_r = freq[w:w + l]
    h_r = het[w:w + l]
    a_r = ambient[w:w + l]
    s_d = rng.integers(0, k, size=m_sing)
    pairs = np.array([(a, b) for a in range(k) for b in range(a + 1, k)], dtype=np.int64)
    dp = pairs[rng.integers(0, len(pairs), size=m_doub)]
    orient = rng.integers(0, 2, size=m_doub)
    x_r, _ = load_libraries(rng, *split_expression(rng, g_r, h_r, s_d, dp, orient, minor))
    b_read = rho_r + 0.04
    p_r = 0.009 + 0.982 * ((1.0 - b_read) * x_r + b_read * a_r[None, :])
    is_b = (rng.random((m, l)) < burst) & (d_r > 0)
    alt_r = np.where(is_b, (rng.random((m, l)) < p_r) * d_r, rng.binomial(d_r, p_r)).astype(np.uint8)
    ref_r = (d_r - alt_r).astype(np.uint8)
    readout_probe = {
        "alt": np.ascontiguousarray(alt_r, dtype=np.uint8),
        "ref": np.ascontiguousarray(ref_r, dtype=np.uint8),
        "k": int(k),
        "freq": f_r.copy(),
        "het": h_r.copy(),
        "ambient": a_r.copy(),
        "rho": float(rho_r),
        "rate": 0.0,
        "burst": float(burst),
        "minor": float(minor),
        "prior": float(prior),
    }

    return {
        "disc_zero": disc_zero,
        "disc_nonzero": disc_nonzero,
        "readout": readout_probe,
    }
