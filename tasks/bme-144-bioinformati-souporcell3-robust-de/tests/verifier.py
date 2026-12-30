"""Independent hidden verifier for the split-library rolling donor panel assay."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
INSTALLED_BIN = "/usr/local/bin/project"

EXPECTED_SHA256 = {
    "bridge.py": "7580cdb548437290bad54133af44c3119bd64241f7aad5ee2bc34d7f5d46d7a0",
    "engine.rs": "c6743c6ac4aa4cef2bfc93859daf2bf801a5472546cb5824c50697f4b60c0654",
}

TOTAL_BUDGET_SEC = 960.0
COMPILE_TIMEOUT_SEC = 60.0
PARITY_BIN_TIMEOUT_SEC = 30.0
PROBE_TIMEOUT_SEC = 60.0
CALL_TIMEOUT_SEC = 120.0
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_COMBINED_RSS_MIB = 3072.0

DISCOVERY_RECALL_FLOOR = 0.80
DISCOVERY_ARI_FLOOR = 0.83

AXES = ("Dosage", "Singlet", "Escape", "Doublet", "Pair")
REGIMES = ("Skew", "Sibships", "Coincidence", "Compound")

CAPS = {
    "Skew": (0.2529, 0.1736, 0.2219, 1.0245, 0.5051),
    "Sibships": (0.2564, 0.3082, 0.2155, 1.2688, 0.6278),
    "Coincidence": (0.2494, 0.1801, 0.2265, 1.0097, 0.4997),
    "Compound": (0.2651, 0.2517, 0.2050, 1.1760, 0.6026),
    "Pooled": (0.2560, 0.2299, 0.2172, 1.1197, 0.5596),
}

WORKER_SCRIPT = r"""
import os
import resource
import sys
import numpy as np

cwd = os.getcwd()
sys.path = [cwd] + [p for p in sys.path if p not in ("", cwd, "/workspace", "/tests")]
limit = 64 * 1024 * 1024
resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))

module, in_path, out_path = sys.argv[1:]
with np.load(in_path, allow_pickle=False) as z:
    data = {key: z[key].item() if z[key].ndim == 0 else z[key] for key in z}

n, l = data["alt"].shape
k = int(data["k"])

if module == "cluster":
    from cluster import initialize
    result = initialize(**data)
    shapes = [(k, l), (n,), (k,)]
elif module == "consensus":
    from consensus import resolve
    result = resolve(**data)
    shapes = [(k, l), (n, k * (k + 1) // 2)]
else:
    raise ValueError(f"unknown module: {module}")

if not isinstance(result, (tuple, list)) or len(result) != len(shapes):
    raise ValueError(f"expected tuple/list of length {len(shapes)}")

with open(out_path, "wb") as out:
    for arr, shape in zip(result, shapes, strict=True):
        a = np.asarray(arr)
        if a.shape != shape:
            raise ValueError(f"expected shape {shape}, got {a.shape}")
        if a.dtype.kind not in "biuf":
            raise ValueError(f"expected real numeric array, got dtype {a.dtype}")
        out.write(np.ascontiguousarray(a, dtype="<f8").tobytes())
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def snapshot_workspace() -> dict[str, str]:
    snap: dict[str, str] = {}
    for root, dirs, files in os.walk(WORKSPACE, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for fname in sorted(files):
            if fname.endswith(".pyc"):
                continue
            p = Path(root) / fname
            rel = str(p.relative_to(WORKSPACE))
            if p.is_symlink():
                snap[rel] = f"SYMLINK->{os.readlink(p)}"
            elif p.is_file():
                snap[rel] = sha256_file(p)
            else:
                snap[rel] = "OTHER"
    return snap


def check_array(arr: np.ndarray, shape: tuple[int, ...], lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    a = np.asarray(arr)
    if a.shape != shape:
        raise ValueError(f"expected shape {shape}, got {a.shape}")
    if a.dtype.kind not in "biuf":
        raise ValueError(f"expected real numeric dtype, got {a.dtype}")
    if not np.isfinite(a).all():
        raise ValueError("non-finite values in output")
    af = np.asarray(a, dtype=np.float64)
    if float(af.min()) < lo or float(af.max()) > hi:
        raise ValueError(f"values out of range [{lo}, {hi}]: [{af.min()}, {af.max()}]")
    return af


def trusted_project_raw(
    data: dict,
    result: tuple[np.ndarray, np.ndarray, np.ndarray],
    executable: str,
    timeout: float = PARITY_BIN_TIMEOUT_SEC,
) -> bytes:
    n, l = data["alt"].shape
    k = int(data["k"])
    start, w, lock = result
    start = check_array(start, (k, l), 0.001, 0.999)
    w = check_array(w, (n,), 0.0, 1.0)
    lock = check_array(lock, (k,), 0.0, 1.0)
    if not np.array_equal(lock, lock.astype(bool)) or int(lock.sum()) > k // 2:
        raise ValueError("invalid lock mask")
    raw = (
        np.ascontiguousarray(data["alt"], dtype="u1").tobytes()
        + np.ascontiguousarray(data["ref"], dtype="u1").tobytes()
        + lock.astype("u1").tobytes()
        + w.astype("<f4").tobytes()
        + start.astype("<f4").tobytes()
    )
    proc = subprocess.run(
        [executable, str(n), str(k), str(l)],
        input=raw,
        capture_output=True,
        timeout=timeout,
        check=True,
    )
    expected_len = n + 2 * k * l * 4
    if len(proc.stdout) != expected_len:
        raise ValueError(f"projection output length {len(proc.stdout)} != {expected_len}")
    return proc.stdout


def parse_projection(buf: bytes, n: int, k: int, l: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    labels = np.frombuffer(buf, "u1", n).copy()
    a, d = np.frombuffer(buf, "<f4", offset=n).reshape(2, k, l).astype(np.float64)
    return labels, {"count": a - 1.0, "total": d - 2.0}


def trusted_validate_readout(
    data: dict, result: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    k = int(data["k"])
    m, l = data["alt"].shape
    g, p = result
    g = check_array(g, (k, l), 0.0, 1.0)
    p = check_array(p, (m, k * (k + 1) // 2), 0.0, 1.0)
    if float(np.max(np.abs(p.sum(axis=1) - 1.0))) > 1e-6:
        raise ValueError(f"assignment rows must sum to one within 1e-6 (max err {np.max(np.abs(p.sum(axis=1) - 1.0)):.3e})")
    return g, p


def trusted_transfer(data: dict, probability: np.ndarray) -> dict[str, np.ndarray]:
    k = int(data["k"])
    w = data["alt"].shape[1] // 2
    mass = np.ascontiguousarray(probability[:, :k].T, dtype=np.float64)
    alt = data["alt"][:, w:]
    d = alt + data["ref"][:, w:]
    discount = 1.0 / (1.0 + float(data["burst"]) * np.maximum(d.astype(np.float64) - 1.0, 0.0))
    zeros = np.zeros((k, w), dtype=np.float64)
    return {
        "count": np.hstack((mass @ (alt * discount), zeros)),
        "total": np.hstack((mass @ (d * discount), zeros)),
    }


def trusted_retain(
    data: dict, dosage: np.ndarray, probability: np.ndarray
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    stats = trusted_transfer(data, probability)
    w = data["alt"].shape[1] // 2
    rank = np.argsort(-np.var(dosage[:, w:], axis=0), kind="stable")
    keep_n = (2 * w) // 3
    for value in stats.values():
        value[:, rank[keep_n:]] = 0.0
    return stats, rank[:keep_n]


class IsolatedRunner:
    def __init__(self, tmp_root: Path):
        self.tmp_root = tmp_root
        self.max_worker_rss_kib = 0

    def run_call(self, module: str, data: dict, timeout_sec: float) -> tuple[np.ndarray, ...]:
        if timeout_sec <= 0.1:
            raise TimeoutError("overall verifier time budget exhausted")
        src_file = WORKSPACE / f"{module}.py"
        work_dir = Path(tempfile.mkdtemp(prefix=f"w_{module}_", dir=self.tmp_root))
        try:
            shutil.copyfile(src_file, work_dir / f"{module}.py")
            in_path = work_dir / "input.npz"
            out_path = work_dir / "output.bin"
            np.savez(in_path, **data)

            env = {
                "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
                "HOME": str(work_dir),
                "TMPDIR": str(work_dir),
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }

            proc = subprocess.Popen(
                [sys.executable, "-B", "-c", WORKER_SCRIPT, module, str(in_path), str(out_path)],
                cwd=str(work_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )

            timed_out = False

            def _kill_group():
                nonlocal timed_out
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

            timer = threading.Timer(timeout_sec, _kill_group)
            timer.daemon = True
            timer.start()
            try:
                _, status, rusage = os.wait4(proc.pid, 0)
            finally:
                timer.cancel()

            self.max_worker_rss_kib = max(self.max_worker_rss_kib, int(rusage.ru_maxrss))
            stderr_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()

            if timed_out:
                raise TimeoutError(f"{module} call exceeded timeout {timeout_sec:.1f}s")
            if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
                code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
                tail = stderr_txt.strip().splitlines()[-4:] if stderr_txt.strip() else []
                raise RuntimeError(f"{module} worker failed (rc={code}): {' | '.join(tail)}")

            if not out_path.is_file():
                raise RuntimeError(f"{module} worker produced no output file")
            fsize = out_path.stat().st_size
            if fsize > MAX_FILE_BYTES:
                raise ValueError(f"{module} output exceeds 64 MiB ({fsize} bytes)")

            raw = out_path.read_bytes()
            n, l = data["alt"].shape
            k = int(data["k"])
            if module == "cluster":
                shapes = [(k, l), (n,), (k,)]
            else:
                shapes = [(k, l), (n, k * (k + 1) // 2)]

            expected_bytes = sum(int(np.prod(s)) * 8 for s in shapes)
            if len(raw) != expected_bytes:
                raise ValueError(f"{module} output size {len(raw)} != expected {expected_bytes}")

            arrays = []
            offset = 0
            for s in shapes:
                nbytes = int(np.prod(s)) * 8
                arr = np.frombuffer(raw, dtype="<f8", count=int(np.prod(s)), offset=offset).reshape(s).copy()
                arrays.append(arr)
                offset += nbytes

            if module == "cluster":
                start = check_array(arrays[0], (k, l), 0.001, 0.999)
                rel = check_array(arrays[1], (n,), 0.0, 1.0)
                lock = check_array(arrays[2], (k,), 0.0, 1.0)
                if not np.array_equal(lock, lock.astype(bool)) or int(lock.sum()) > k // 2:
                    raise ValueError("invalid lock mask")
                return (start, rel, lock)
            else:
                g, p = trusted_validate_readout(data, (arrays[0], arrays[1]))
                return (g, p)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


# ---------- Hidden Synthetic Assay Generator (strictly per CONTRACT.md) ----------

def make_pedigree_haplotypes(
    rng: np.random.Generator, k: int, total_loci: int, freq: np.ndarray, families: list[tuple[int, int]]
) -> np.ndarray:
    """Generate (k, 2, total_loci) haplotypes with exact marginal Bernoulli(freq)."""
    haps = np.zeros((k, 2, total_loci), dtype=np.uint8)
    assigned = [False] * k
    idx = 0
    for n_sibs, include_parents in families:
        p0 = (rng.random((2, total_loci)) < freq[None, :]).astype(np.uint8)
        p1 = (rng.random((2, total_loci)) < freq[None, :]).astype(np.uint8)
        if include_parents >= 1 and idx < k:
            haps[idx] = p0
            assigned[idx] = True
            idx += 1
        if include_parents >= 2 and idx < k:
            haps[idx] = p1
            assigned[idx] = True
            idx += 1
        for _ in range(n_sibs):
            if idx >= k:
                break
            c0 = rng.integers(0, 2, size=total_loci)
            c1 = rng.integers(0, 2, size=total_loci)
            haps[idx, 0] = np.where(c0 == 0, p0[0], p0[1])
            haps[idx, 1] = np.where(c1 == 0, p1[0], p1[1])
            assigned[idx] = True
            idx += 1
    for i in range(k):
        if not assigned[i]:
            haps[i] = (rng.random((2, total_loci)) < freq[None, :]).astype(np.uint8)
    return haps[rng.permutation(k)]


def draw_depths(
    rng: np.random.Generator,
    n_rows: int,
    active_mask: np.ndarray,
    mean_cov: float,
    depth_probs: np.ndarray,
    n_modules: int = 6,
    mod_strength: float = 0.9,
    min_cov: int = 12,
) -> np.ndarray:
    """Draw integer depths in {0,1,2,3,4} varying by row, locus, and expression module."""
    w = len(active_mask)
    active_idx = np.flatnonzero(active_mask)
    n_act = len(active_idx)
    loc_rate = rng.lognormal(0.0, 0.42, size=n_act)
    loc_rate /= loc_rate.mean()
    loc_mod = rng.integers(0, n_modules, size=n_act)
    row_mod_w = rng.lognormal(0.0, mod_strength, size=(n_rows, n_modules))
    row_mod_w /= row_mod_w.mean(axis=1, keepdims=True)
    row_scale = rng.lognormal(0.0, 0.26, size=(n_rows, 1))
    rate = mean_cov * row_scale * loc_rate[None, :] * row_mod_w[:, loc_mod]
    p_cov = 1.0 - np.exp(-rate)
    covered = rng.random((n_rows, n_act)) < p_cov
    counts = covered.sum(axis=1)
    for r in np.flatnonzero(counts < min_cov):
        need = min_cov - int(counts[r])
        uncov = np.flatnonzero(~covered[r])
        weights = p_cov[r, uncov] + 1e-6
        weights /= weights.sum()
        covered[r, rng.choice(uncov, size=need, replace=False, p=weights)] = True
    d_act = np.zeros((n_rows, n_act), dtype=np.uint8)
    d_act[covered] = rng.choice(np.array([1, 2, 3, 4], dtype=np.uint8), size=int(covered.sum()), p=depth_probs)
    d = np.zeros((n_rows, w), dtype=np.uint8)
    d[:, active_idx] = d_act
    return d


def generate_experiment(seed: int, regime: str) -> dict:
    rng = np.random.default_rng(seed)
    if regime == "Skew":
        k = int(rng.integers(18, 25))
        w = int(rng.integers(528, 609))
        n_disc = int(rng.integers(1750, 2251))
        m_lane = int(rng.integers(70, 91)) * 10
        rho = float(rng.uniform(0.08, 0.14))
        rate = float(rng.uniform(0.15, 0.22))
        families: list[tuple[int, int]] = []
        skew_type = "heavy"
        het_mode = "strong_mix"
        burst_range = (0.37, 0.57)
        minor_range = (0.18, 0.24)
        prior_range = (0.24, 0.33)
        disc_cov = 0.094
        read_cov = 0.061
        depth_probs = np.array([0.40, 0.30, 0.19, 0.11])
    elif regime == "Sibships":
        k = int(rng.integers(18, 25))
        w = int(rng.integers(528, 609))
        n_disc = int(rng.integers(1750, 2251))
        m_lane = int(rng.integers(70, 91)) * 10
        rho = float(rng.uniform(0.07, 0.13))
        rate = float(rng.uniform(0.08, 0.16))
        families = [(4, 2), (3, 2), (3, 1), (2, 1)]
        skew_type = "mild"
        het_mode = "strong_mix"
        burst_range = (0.35, 0.55)
        minor_range = (0.195, 0.255)
        prior_range = (0.23, 0.32)
        disc_cov = 0.096
        read_cov = 0.0715
        depth_probs = np.array([0.40, 0.30, 0.19, 0.11])
    elif regime == "Coincidence":
        k = int(rng.integers(16, 20))
        w = int(rng.integers(528, 609))
        n_disc = int(rng.integers(1700, 2151))
        m_lane = int(rng.integers(68, 89)) * 10
        rho = float(rng.uniform(0.085, 0.145))
        rate = float(rng.uniform(0.10, 0.18))
        families = []
        skew_type = "mild"
        het_mode = "very_strong"
        burst_range = (0.50, 0.65)
        minor_range = (0.17, 0.205)
        prior_range = (0.30, 0.36)
        disc_cov = 0.092
        read_cov = 0.0585
        depth_probs = np.array([0.34, 0.30, 0.21, 0.15])
    elif regime == "Compound":
        k = int(rng.integers(18, 24))
        w = int(rng.integers(512, 593))
        n_disc = int(rng.integers(1700, 2201))
        m_lane = int(rng.integers(70, 89)) * 10
        rho = float(rng.uniform(0.09, 0.15))
        rate = float(rng.uniform(0.14, 0.22))
        families = [(3, 1), (3, 1), (2, 1)]
        skew_type = "heavy"
        het_mode = "very_strong"
        burst_range = (0.47, 0.65)
        minor_range = (0.195, 0.255)
        prior_range = (0.26, 0.35)
        disc_cov = 0.096
        read_cov = 0.0705
        depth_probs = np.array([0.38, 0.30, 0.19, 0.13])
    else:
        raise ValueError(f"unknown regime {regime}")

    L = 2 * w
    total_loci = 6 * w
    freq = np.clip(rng.beta(1.5, 1.5, size=total_loci), 0.07, 0.93)
    if het_mode == "very_strong":
        het = np.clip(
            0.5 + rng.choice([-1.0, 1.0], size=total_loci) * rng.uniform(0.28, 0.42, size=total_loci),
            0.07,
            0.93,
        )
    else:
        het = np.clip(
            0.5 + rng.choice([-1.0, 1.0], size=total_loci) * rng.uniform(0.16, 0.34, size=total_loci),
            0.12,
            0.88,
        )

    haps = make_pedigree_haplotypes(rng, k, total_loci, freq, families)
    dosages = haps.sum(axis=1) * 0.5

    n_dbl = round(n_disc * rate)
    n_sng = n_disc - n_dbl
    if skew_type == "heavy":
        raw_w = np.exp(np.linspace(-1.85, 1.55, k))[rng.permutation(k)]
    else:
        raw_w = rng.lognormal(0.0, 0.30, size=k)
    counts = np.full(k, 26, dtype=np.int64)
    rem = n_sng - 26 * k
    if rem > 0:
        counts += rng.multinomial(rem, raw_w / raw_w.sum())

    pool_w = counts / counts.sum()
    ambient = np.clip(pool_w @ dosages + rng.normal(0.0, 0.03, size=total_loci), 0.01, 0.99)

    disc_donors = np.repeat(np.arange(k), counts)
    disc_is_dbl = np.zeros(n_disc, dtype=bool)
    disc_sng_truth = np.full(n_disc, -1, dtype=np.int64)

    dos_ab, het_ab, amb_ab = dosages[:, :L], het[:L], ambient[:L]
    expr_ab = np.where(dos_ab == 0.5, het_ab[None, :], dos_ab)

    x_disc = np.zeros((n_disc, L), dtype=np.float64)
    x_disc[:n_sng] = expr_ab[disc_donors]
    disc_sng_truth[:n_sng] = disc_donors

    p_donor = counts / counts.sum()
    for i in range(n_dbl):
        a = int(rng.choice(k, p=p_donor))
        p2 = p_donor.copy()
        p2[a] = 0.0
        p2 /= p2.sum()
        b = int(rng.choice(k, p=p2))
        disc_is_dbl[n_sng + i] = True
        x_disc[n_sng + i] = 0.5 * (expr_ab[a] + expr_ab[b])

    order = rng.permutation(n_disc)
    x_disc = x_disc[order]
    disc_is_dbl = disc_is_dbl[order]
    disc_sng_truth = disc_sng_truth[order]

    d_disc = draw_depths(
        rng, n_disc, np.ones(L, dtype=bool), disc_cov, depth_probs, n_modules=6, mod_strength=0.55, min_cov=12
    )
    p_obs = 0.009 + 0.982 * ((1.0 - rho) * x_disc + rho * amb_ab[None, :])
    alt_disc = rng.binomial(d_disc, p_obs).astype(np.uint8)
    ref_disc = (d_disc - alt_disc).astype(np.uint8)

    disc_data = {
        "alt": alt_disc,
        "ref": ref_disc,
        "k": int(k),
        "freq": freq[:L].copy(),
        "het": het[:L].copy(),
        "ambient": amb_ab.copy(),
        "rho": float(rho),
        "rate": float(rate),
    }

    lane_params = []
    for _ in range(4):
        lane_params.append(
            {
                "burst": float(rng.uniform(*burst_range)),
                "minor": float(rng.uniform(*minor_range)),
                "prior": float(rng.uniform(*prior_range)),
                "m": int(m_lane),
                "read_cov": float(read_cov * rng.uniform(0.93, 1.07)),
                "depth_probs": depth_probs,
            }
        )

    return {
        "regime": regime,
        "k": k,
        "w": w,
        "L": L,
        "rho": rho,
        "rate": rate,
        "freq": freq,
        "het": het,
        "ambient": ambient,
        "dosages": dosages,
        "disc_data": disc_data,
        "disc_is_dbl": disc_is_dbl,
        "disc_sng_truth": disc_sng_truth,
        "lane_params": lane_params,
        "rng": rng,
    }


def generate_lane(exp: dict, lane_idx: int, active_left_mask: np.ndarray) -> tuple[dict, dict]:
    rng = exp["rng"]
    k, w, L, rho = exp["k"], exp["w"], exp["L"], exp["rho"]
    lp = exp["lane_params"][lane_idx]
    M, D = lp["m"], lp["m"] // 2
    burst, minor, prior, cov, depth_probs = (
        lp["burst"],
        lp["minor"],
        lp["prior"],
        lp["read_cov"],
        lp["depth_probs"],
    )

    start = (lane_idx + 1) * w
    end = start + L
    dos_panel = exp["dosages"][:, start:end]
    freq_p = exp["freq"][start:end].copy()
    het_p = exp["het"][start:end].copy()
    amb_p = exp["ambient"][start:end].copy()

    n_dbl = round(D * prior)
    n_sng = D - n_dbl

    expr0 = np.where(dos_panel == 0.5, het_p[None, :], dos_panel)
    expr1 = np.where(dos_panel == 0.5, 1.0 - het_p[None, :], dos_panel)
    expr = np.stack([expr0, expr1], axis=1)
    pairs_a, pairs_b = np.triu_indices(k, 1)

    is_dbl = np.zeros(D, dtype=bool)
    is_dbl[n_sng:] = True
    sng_donor = np.full(D, -1, dtype=np.int64)
    dbl_pair = np.full((D, 2), -1, dtype=np.int64)
    x_lib1 = np.zeros((D, L), dtype=np.float64)
    x_lib2 = np.zeros((D, L), dtype=np.float64)

    d_sng = rng.integers(0, k, size=n_sng)
    s_sng = rng.integers(0, 2, size=n_sng)
    sng_donor[:n_sng] = d_sng
    x_lib1[:n_sng] = expr[d_sng, s_sng]
    x_lib2[:n_sng] = x_lib1[:n_sng]

    p_idx = rng.integers(0, len(pairs_a), size=n_dbl)
    da, db = pairs_a[p_idx], pairs_b[p_idx]
    sa = rng.integers(0, 2, size=n_dbl)
    sb = rng.integers(0, 2, size=n_dbl)
    orient = rng.integers(0, 2, size=n_dbl)
    ea, eb = expr[da, sa], expr[db, sb]
    w_a1 = np.where(orient == 0, minor, 1.0 - minor)[:, None]
    x_lib1[n_sng:] = w_a1 * ea + (1.0 - w_a1) * eb
    x_lib2[n_sng:] = (1.0 - w_a1) * ea + w_a1 * eb
    dbl_pair[n_sng:, 0] = da
    dbl_pair[n_sng:, 1] = db

    perm_d = rng.permutation(D)
    is_dbl = is_dbl[perm_d]
    sng_donor = sng_donor[perm_d]
    dbl_pair = dbl_pair[perm_d]
    x_lib1 = x_lib1[perm_d]
    x_lib2 = x_lib2[perm_d]

    x_rows = np.zeros((M, L), dtype=np.float64)
    row_is_dbl = np.zeros(M, dtype=bool)
    row_sng = np.full(M, -1, dtype=np.int64)
    row_pair = np.full((M, 2), -1, dtype=np.int64)
    for g in range(D // 5):
        bd, br = 5 * g, 10 * g
        x_rows[br : br + 5] = x_lib1[bd : bd + 5]
        row_is_dbl[br : br + 5] = is_dbl[bd : bd + 5]
        row_sng[br : br + 5] = sng_donor[bd : bd + 5]
        row_pair[br : br + 5] = dbl_pair[bd : bd + 5]
        p5 = rng.permutation(5)
        x_rows[br + 5 : br + 10] = x_lib2[bd + p5]
        row_is_dbl[br + 5 : br + 10] = is_dbl[bd + p5]
        row_sng[br + 5 : br + 10] = sng_donor[bd + p5]
        row_pair[br + 5 : br + 10] = dbl_pair[bd + p5]

    d_left = draw_depths(
        rng,
        M,
        active_left_mask,
        cov * (w / float(active_left_mask.sum())) * 0.92,
        depth_probs,
        n_modules=6,
        mod_strength=0.9,
        min_cov=12,
    )
    d_right = draw_depths(
        rng, M, np.ones(w, dtype=bool), cov, depth_probs, n_modules=6, mod_strength=0.9, min_cov=12
    )
    d_all = np.hstack([d_left, d_right])

    b_read = rho + 0.04
    p_obs = 0.009 + 0.982 * ((1.0 - b_read) * x_rows + b_read * amb_p[None, :])
    is_burst = (d_all > 1) & (rng.random((M, L)) < burst)
    alt = np.zeros((M, L), dtype=np.uint8)
    ind_mask = (d_all > 0) & (~is_burst)
    alt[ind_mask] = rng.binomial(d_all[ind_mask], p_obs[ind_mask]).astype(np.uint8)
    if is_burst.any():
        alt[is_burst] = d_all[is_burst] * (rng.random(int(is_burst.sum())) < p_obs[is_burst]).astype(np.uint8)
    ref = (d_all - alt).astype(np.uint8)

    data = {
        "alt": alt,
        "ref": ref,
        "k": int(k),
        "freq": freq_p,
        "het": het_p,
        "ambient": amb_p,
        "rho": float(rho),
        "rate": float(exp["rate"]),
        "burst": float(burst),
        "minor": float(minor),
        "prior": float(prior),
    }
    truth = {"dosage": dos_panel, "is_dbl": row_is_dbl, "sng": row_sng, "pair": row_pair}
    return data, truth


def generate_probe_fixtures(seed: int = 910001) -> dict:
    """Validity and determinism probes: K=6, L=160, N=180, M=120, >=15 singlets/donor."""
    rng = np.random.default_rng(seed)
    k, w, L, N, M = 6, 80, 160, 180, 120
    total_loci = 3 * w
    freq = np.clip(rng.beta(1.5, 1.5, size=total_loci), 0.1, 0.9)
    het = np.clip(0.5 + rng.choice([-1.0, 1.0], size=total_loci) * rng.uniform(0.15, 0.35, size=total_loci), 0.12, 0.88)
    haps = (rng.random((k, 2, total_loci)) < freq[None, None, :]).astype(np.uint8)
    dos = haps.sum(axis=1) * 0.5
    ambient = np.clip(dos.mean(axis=0), 0.02, 0.98)
    rho = 0.09
    depth_probs = np.array([0.4, 0.3, 0.2, 0.1])

    def _make_disc(rate: float) -> dict:
        n_dbl = round(N * rate)
        n_sng = N - n_dbl
        counts = np.full(k, 15, dtype=np.int64)
        counts += rng.multinomial(n_sng - 15 * k, np.full(k, 1.0 / k))
        donors = np.repeat(np.arange(k), counts)
        expr_ab = np.where(dos[:, :L] == 0.5, het[None, :L], dos[:, :L])
        x = np.zeros((N, L), dtype=np.float64)
        x[:n_sng] = expr_ab[donors]
        p_d = counts / counts.sum()
        for i in range(n_dbl):
            a = int(rng.choice(k, p=p_d))
            p2 = p_d.copy()
            p2[a] = 0.0
            p2 /= p2.sum()
            b = int(rng.choice(k, p=p2))
            x[n_sng + i] = 0.5 * (expr_ab[a] + expr_ab[b])
        x = x[rng.permutation(N)]
        d = draw_depths(rng, N, np.ones(L, dtype=bool), 0.30, depth_probs, n_modules=4, mod_strength=0.4, min_cov=14)
        p_obs = 0.009 + 0.982 * ((1.0 - rho) * x + rho * ambient[None, :L])
        alt = rng.binomial(d, p_obs).astype(np.uint8)
        ref = (d - alt).astype(np.uint8)
        return {
            "alt": alt,
            "ref": ref,
            "k": k,
            "freq": freq[:L].copy(),
            "het": het[:L].copy(),
            "ambient": ambient[:L].copy(),
            "rho": rho,
            "rate": rate,
        }

    disc_zero = _make_disc(0.0)
    disc_dbl = _make_disc(0.15)

    # Readout probe on panel (B, C) = w..3w, dense enough that any 2/3 retained mask keeps >=12 covered loci
    D = M // 2
    prior, minor, burst = 0.25, 0.22, 0.45
    n_dbl = round(D * prior)
    n_sng = D - n_dbl
    dos_bc = dos[:, w : 3 * w]
    het_bc = het[w : 3 * w]
    amb_bc = ambient[w : 3 * w]
    expr0 = np.where(dos_bc == 0.5, het_bc[None, :], dos_bc)
    expr1 = np.where(dos_bc == 0.5, 1.0 - het_bc[None, :], dos_bc)
    expr = np.stack([expr0, expr1], axis=1)
    pairs_a, pairs_b = np.triu_indices(k, 1)

    x1 = np.zeros((D, L))
    x2 = np.zeros((D, L))
    ds = rng.integers(0, k, size=n_sng)
    ss = rng.integers(0, 2, size=n_sng)
    x1[:n_sng] = expr[ds, ss]
    x2[:n_sng] = x1[:n_sng]
    pidx = rng.integers(0, len(pairs_a), size=n_dbl)
    da, db = pairs_a[pidx], pairs_b[pidx]
    sa, sb, ori = rng.integers(0, 2, size=n_dbl), rng.integers(0, 2, size=n_dbl), rng.integers(0, 2, size=n_dbl)
    wa = np.where(ori == 0, minor, 1.0 - minor)[:, None]
    x1[n_sng:] = wa * expr[da, sa] + (1.0 - wa) * expr[db, sb]
    x2[n_sng:] = (1.0 - wa) * expr[da, sa] + wa * expr[db, sb]
    pd = rng.permutation(D)
    x1, x2 = x1[pd], x2[pd]
    x_rows = np.zeros((M, L))
    for g in range(D // 5):
        x_rows[10 * g : 10 * g + 5] = x1[5 * g : 5 * g + 5]
        x_rows[10 * g + 5 : 10 * g + 10] = x2[5 * g + rng.permutation(5)]

    dl = draw_depths(rng, M, np.ones(w, dtype=bool), 0.55, depth_probs, n_modules=4, mod_strength=0.3, min_cov=24)
    dr = draw_depths(rng, M, np.ones(w, dtype=bool), 0.55, depth_probs, n_modules=4, mod_strength=0.3, min_cov=24)
    d_all = np.hstack([dl, dr])
    b_read = rho + 0.04
    p_obs = 0.009 + 0.982 * ((1.0 - b_read) * x_rows + b_read * amb_bc[None, :])
    is_b = (d_all > 1) & (rng.random((M, L)) < burst)
    alt_r = np.zeros((M, L), dtype=np.uint8)
    ind = (d_all > 0) & (~is_b)
    alt_r[ind] = rng.binomial(d_all[ind], p_obs[ind]).astype(np.uint8)
    if is_b.any():
        alt_r[is_b] = d_all[is_b] * (rng.random(int(is_b.sum())) < p_obs[is_b]).astype(np.uint8)
    ref_r = (d_all - alt_r).astype(np.uint8)

    readout_base = {
        "alt": alt_r,
        "ref": ref_r,
        "k": k,
        "freq": freq[w : 3 * w].copy(),
        "het": het_bc.copy(),
        "ambient": amb_bc.copy(),
        "rho": rho,
        "rate": 0.0,
        "burst": burst,
        "minor": minor,
        "prior": prior,
    }
    return {"disc_zero": disc_zero, "disc_dbl": disc_dbl, "readout_base": readout_base}


def score_discovery(truth_sng: np.ndarray, is_dbl: np.ndarray, labels: np.ndarray, k: int) -> tuple[np.ndarray, float, float]:
    sng = ~is_dbl
    C = np.zeros((k, k), dtype=np.int64)
    np.add.at(C, (truth_sng[sng], labels[sng]), 1)
    _, p = linear_sum_assignment(-C)
    row_sums = C.sum(axis=1)
    recalls = np.array([C[i, p[i]] / float(row_sums[i]) for i in range(k)], dtype=np.float64)

    def B(x: np.ndarray) -> int:
        return int(np.sum(x * (x - 1) // 2))

    J = B(C)
    A = B(row_sums)
    D = B(C.sum(axis=0))
    T = int(C.sum())
    BT = T * (T - 1) // 2
    E = (A * D) / float(BT)
    denom = 0.5 * (A + D) - E
    ari = (J - E) / denom if denom != 0.0 else 0.0
    return p, float(recalls.min()), float(ari)


def score_lane(dosage: np.ndarray, prob: np.ndarray, truth: dict, perm: np.ndarray, k: int) -> np.ndarray:
    d_est = dosage[perm]
    dos_err = float(np.sqrt(np.mean((d_est - truth["dosage"]) ** 2)))

    is_dbl = truth["is_dbl"]
    sng_mask = ~is_dbl
    dbl_mask = is_dbl

    sng_cols = perm[truth["sng"][sng_mask]]
    sng_err = float(np.sqrt(np.mean((1.0 - prob[sng_mask, sng_cols]) ** 2)))

    esc_err = float(np.sqrt(np.mean(prob[dbl_mask, :k].sum(axis=1) ** 2)))

    pairs_true = truth["pair"][dbl_mask]
    pa = perm[pairs_true[:, 0]]
    pb = perm[pairs_true[:, 1]]
    lo = np.minimum(pa, pb)
    hi = np.maximum(pa, pb)
    pair_cols = k + lo * (2 * k - lo - 1) // 2 + (hi - lo - 1)
    dbl_err = float(np.sqrt(np.mean(-np.log(np.maximum(prob[dbl_mask, pair_cols], 1e-12)))))

    pred_pair_col = k + np.argmax(prob[dbl_mask, k:], axis=1)
    pair_err = float(np.sqrt(np.mean((pred_pair_col != pair_cols).astype(np.float64))))
    return np.array([dos_err, sng_err, esc_err, dbl_err, pair_err], dtype=np.float64)


def check_determinism(first: tuple[np.ndarray, ...], second: tuple[np.ndarray, ...]) -> tuple[bool, float]:
    max_rel = 0.0
    for a, b in zip(first, second, strict=True):
        diff = np.abs(a - b)
        tol = 1e-6 * (1.0 + np.abs(b))
        ratio = float(np.max(diff / tol)) if diff.size else 0.0
        max_rel = max(max_rel, ratio)
        if np.any(diff > tol):
            return False, max_rel
    return True, max_rel


def main() -> None:
    t_main = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(os.environ.get("VERIFIER_TMP_ROOT") or tempfile.mkdtemp(prefix="vroot_"))
    cases: list[dict] = []

    def add_case(name: str, family: str, passed: bool, detail: str = "", metrics: dict | None = None) -> None:
        entry = {"name": name, "family": family, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)

    ws_before = snapshot_workspace()
    runner = IsolatedRunner(tmp_root)
    fresh_bin = str(tmp_root / "project_fresh")

    # ===== Family 1: integrity_and_parity =====
    files_ok = True
    for mod_name in ("cluster.py", "consensus.py"):
        p = WORKSPACE / mod_name
        ok = p.exists() and (not p.is_symlink()) and p.is_file()
        add_case(f"regular_file_{mod_name}", "integrity_and_parity", ok, "" if ok else f"{p} missing or symlink")
        files_ok = files_ok and ok

    integrity_ok = True
    for fname, expected in EXPECTED_SHA256.items():
        p = WORKSPACE / fname
        if p.exists() and (not p.is_symlink()) and p.is_file():
            got = sha256_file(p)
            ok = got == expected
            detail = "" if ok else f"sha256 mismatch: got {got}, expected {expected}"
        else:
            ok = False
            detail = f"{p} missing or not a regular file"
        add_case(f"sha256_{fname}", "integrity_and_parity", ok, detail)
        integrity_ok = integrity_ok and ok

    compiled_ok = False
    if integrity_ok:
        try:
            subprocess.run(
                ["rustc", "--edition=2021", "-O", str(WORKSPACE / "engine.rs"), "-o", fresh_bin],
                check=True,
                capture_output=True,
                timeout=COMPILE_TIMEOUT_SEC,
            )
            compiled_ok = True
            add_case("fresh_engine_compile", "integrity_and_parity", True)
        except Exception as exc:
            add_case("fresh_engine_compile", "integrity_and_parity", False, str(exc))
    else:
        add_case("fresh_engine_compile", "integrity_and_parity", False, "skipped due to source integrity failure")

    # Small adversarial parity fixture with exact ties, locks, and zero reliability
    if compiled_ok:
        try:
            k_p, l_p, n_p = 4, 24, 16
            alt_p = np.zeros((n_p, l_p), dtype=np.uint8)
            ref_p = np.zeros((n_p, l_p), dtype=np.uint8)
            for i in range(n_p):
                for j in range(0, l_p, 2):
                    alt_p[i, j] = (i + j) % 3
                    ref_p[i, j] = 3 - alt_p[i, j]
            # Exact ties between profiles 0 and 1, locked profiles 0 and 2, zero reliability on rows 0, 5, 10
            start_p = np.full((k_p, l_p), 0.5, dtype=np.float64)
            start_p[0] = 0.25
            start_p[1] = 0.25
            start_p[2] = 0.80
            start_p[3] = 0.15
            w_p = np.ones(n_p, dtype=np.float64)
            w_p[[0, 5, 10]] = 0.0
            lock_p = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
            data_p = {"alt": alt_p, "ref": ref_p, "k": k_p}

            raw_inst = trusted_project_raw(data_p, (start_p, w_p, lock_p), INSTALLED_BIN, PARITY_BIN_TIMEOUT_SEC)
            raw_fresh = trusted_project_raw(data_p, (start_p, w_p, lock_p), fresh_bin, PARITY_BIN_TIMEOUT_SEC)
            byte_eq = raw_inst == raw_fresh
            # Check semantic invariants: tie breaks to first index, zero-weight droplet gets valid label
            labels_p, stats_p = parse_projection(raw_fresh, n_p, k_p, l_p)
            # Zero-reliability weight check: total sum over all clusters & loci equals sum of d over positive-weight rows
            pos_d = float((alt_p[w_p > 0] + ref_p[w_p > 0]).sum())
            got_d = float(stats_p["total"].sum())
            w_zero_ok = abs(pos_d - got_d) < 1e-2
            ok = byte_eq and w_zero_ok and (labels_p.shape == (n_p,))
            add_case(
                "parity_adversarial_fixture",
                "integrity_and_parity",
                ok,
                "" if ok else f"byte_eq={byte_eq} w_zero_ok={w_zero_ok} ({got_d} vs {pos_d})",
            )
        except Exception as exc:
            add_case("parity_adversarial_fixture", "integrity_and_parity", False, str(exc))
    else:
        add_case("parity_adversarial_fixture", "integrity_and_parity", False, "skipped: compile failed")

    # ===== Family 2: validity_and_determinism_probes =====
    probes_ok = False
    if files_ok and compiled_ok:
        probes = generate_probe_fixtures(910001)
        dz = probes["disc_zero"]
        dd = probes["disc_dbl"]
        rb = probes["readout_base"]
        p_ok = True

        res_dz1 = None
        stats_dz = None
        try:
            res_dz1 = runner.run_call("cluster", dz, min(PROBE_TIMEOUT_SEC, TOTAL_BUDGET_SEC - (time.monotonic() - t_main)))
            add_case("probe_disc_zero_rate", "validity_and_determinism_probes", True)
        except Exception as exc:
            p_ok = False
            add_case("probe_disc_zero_rate", "validity_and_determinism_probes", False, str(exc))

        if res_dz1 is not None:
            try:
                raw_inst = trusted_project_raw(dz, res_dz1, INSTALLED_BIN, PARITY_BIN_TIMEOUT_SEC)
                raw_fresh = trusted_project_raw(dz, res_dz1, fresh_bin, PARITY_BIN_TIMEOUT_SEC)
                eq = raw_inst == raw_fresh
                _, stats_dz = parse_projection(raw_fresh, len(dz["alt"]), dz["k"], dz["alt"].shape[1])
                add_case("probe_disc_zero_rate_parity", "validity_and_determinism_probes", eq, "" if eq else "binary byte mismatch")
                p_ok = p_ok and eq
            except Exception as exc:
                p_ok = False
                add_case("probe_disc_zero_rate_parity", "validity_and_determinism_probes", False, str(exc))

            try:
                res_dz2 = runner.run_call("cluster", dz, min(PROBE_TIMEOUT_SEC, TOTAL_BUDGET_SEC - (time.monotonic() - t_main)))
                det_ok, max_rel = check_determinism(res_dz1, res_dz2)
                add_case("probe_disc_zero_rate_determinism", "validity_and_determinism_probes", det_ok, f"max_ratio={max_rel:.3e}")
                p_ok = p_ok and det_ok
            except Exception as exc:
                p_ok = False
                add_case("probe_disc_zero_rate_determinism", "validity_and_determinism_probes", False, str(exc))
        else:
            add_case("probe_disc_zero_rate_parity", "validity_and_determinism_probes", False, "skipped")
            add_case("probe_disc_zero_rate_determinism", "validity_and_determinism_probes", False, "skipped")

        try:
            res_dd = runner.run_call("cluster", dd, min(PROBE_TIMEOUT_SEC, TOTAL_BUDGET_SEC - (time.monotonic() - t_main)))
            trusted_project_raw(dd, res_dd, fresh_bin, PARITY_BIN_TIMEOUT_SEC)
            add_case("probe_disc_nonzero_rate", "validity_and_determinism_probes", True)
        except Exception as exc:
            p_ok = False
            add_case("probe_disc_nonzero_rate", "validity_and_determinism_probes", False, str(exc))

        res_r1 = None
        readout_q1 = None
        if stats_dz is not None:
            w_p = rb["alt"].shape[1] // 2
            cnt_l = stats_dz["count"][:, w_p:].copy()
            tot_l = stats_dz["total"][:, w_p:].copy()
            # Explicitly inject zeros (zero column + individual zero entries) per contract
            cnt_l[:, :4] = 0.0
            tot_l[:, :4] = 0.0
            cnt_l[0, 5:10] = 0.0
            tot_l[0, 5:10] = 0.0
            zeros_r = np.zeros_like(cnt_l)
            readout_q1 = dict(rb, count=np.hstack((cnt_l, zeros_r)), total=np.hstack((tot_l, zeros_r)))
            try:
                res_r1 = runner.run_call("consensus", readout_q1, min(PROBE_TIMEOUT_SEC, TOTAL_BUDGET_SEC - (time.monotonic() - t_main)))
                add_case("probe_readout_projected_zeros", "validity_and_determinism_probes", True)
            except Exception as exc:
                p_ok = False
                add_case("probe_readout_projected_zeros", "validity_and_determinism_probes", False, str(exc))
        else:
            add_case("probe_readout_projected_zeros", "validity_and_determinism_probes", False, "skipped")

        if res_r1 is not None and readout_q1 is not None:
            try:
                res_r2 = runner.run_call("consensus", readout_q1, min(PROBE_TIMEOUT_SEC, TOTAL_BUDGET_SEC - (time.monotonic() - t_main)))
                det_ok, max_rel = check_determinism(res_r1, res_r2)
                add_case("probe_readout_determinism", "validity_and_determinism_probes", det_ok, f"max_ratio={max_rel:.3e}")
                p_ok = p_ok and det_ok
            except Exception as exc:
                p_ok = False
                add_case("probe_readout_determinism", "validity_and_determinism_probes", False, str(exc))

            try:
                t_stats, kept_p = trusted_retain(rb, res_r1[0], res_r1[1])
                w_p = rb["alt"].shape[1] // 2
                disc_mask = np.ones(w_p, dtype=bool)
                disc_mask[kept_p] = False
                alt_t = rb["alt"].copy()
                ref_t = rb["ref"].copy()
                alt_t[:, :w_p][:, disc_mask] = 0
                ref_t[:, :w_p][:, disc_mask] = 0
                readout_q2 = dict(rb, alt=alt_t, ref=ref_t, **t_stats)
                runner.run_call("consensus", readout_q2, min(PROBE_TIMEOUT_SEC, TOTAL_BUDGET_SEC - (time.monotonic() - t_main)))
                add_case("probe_readout_transferred", "validity_and_determinism_probes", True)
            except Exception as exc:
                p_ok = False
                add_case("probe_readout_transferred", "validity_and_determinism_probes", False, str(exc))
        else:
            add_case("probe_readout_determinism", "validity_and_determinism_probes", False, "skipped")
            add_case("probe_readout_transferred", "validity_and_determinism_probes", False, "skipped")

        probes_ok = p_ok
    else:
        for cname in (
            "probe_disc_zero_rate",
            "probe_disc_zero_rate_parity",
            "probe_disc_zero_rate_determinism",
            "probe_disc_nonzero_rate",
            "probe_readout_projected_zeros",
            "probe_readout_determinism",
            "probe_readout_transferred",
        ):
            add_case(cname, "validity_and_determinism_probes", False, "skipped due to pre-check failure")

    # ===== Families 3-6: 24 Scored Experiments (6 per regime) =====
    regime_errors: dict[str, list[np.ndarray]] = {r: [] for r in REGIMES}
    all_exp_errors: list[np.ndarray] = []
    min_recall_global = 1.0
    min_ari_global = 1.0

    for r_idx, regime in enumerate(REGIMES):
        fam_name = f"regime_{regime.lower()}"
        for e_idx in range(6):
            exp_name = f"{regime.lower()}_exp_{e_idx + 1}"
            if not (files_ok and compiled_ok):
                add_case(exp_name, fam_name, False, "skipped due to integrity/compile failure")
                continue
            rem = TOTAL_BUDGET_SEC - (time.monotonic() - t_main)
            if rem <= 1.0:
                add_case(exp_name, fam_name, False, "overall 960s budget exhausted")
                continue

            exp = generate_experiment(740000 + r_idx * 100 + e_idx, regime)
            k, w = exp["k"], exp["w"]
            try:
                disc_res = runner.run_call("cluster", exp["disc_data"], min(CALL_TIMEOUT_SEC, rem))
                raw_proj = trusted_project_raw(exp["disc_data"], disc_res, fresh_bin, PARITY_BIN_TIMEOUT_SEC)
                labels, stats = parse_projection(raw_proj, len(exp["disc_data"]["alt"]), k, exp["L"])
                perm, min_rec, ari = score_discovery(exp["disc_sng_truth"], exp["disc_is_dbl"], labels, k)
                min_recall_global = min(min_recall_global, min_rec)
                min_ari_global = min(min_ari_global, ari)

                cur_stats = {
                    key: np.hstack((val[:, w:], np.zeros_like(val[:, :w]))) for key, val in stats.items()
                }
                active_left = np.ones(w, dtype=bool)
                lane_errs = []
                for lane in range(4):
                    rem = TOTAL_BUDGET_SEC - (time.monotonic() - t_main)
                    if rem <= 1.0:
                        raise TimeoutError("overall 960s budget exhausted")
                    ldata, truth = generate_lane(exp, lane, active_left)
                    query = dict(ldata, **cur_stats)
                    dos, prob = runner.run_call("consensus", query, min(CALL_TIMEOUT_SEC, rem))
                    lane_errs.append(score_lane(dos, prob, truth, perm, k))
                    if lane < 3:
                        cur_stats, kept = trusted_retain(ldata, dos, prob)
                        active_left = np.zeros(w, dtype=bool)
                        active_left[kept] = True

                exp_err = np.mean(lane_errs, axis=0)
                regime_errors[regime].append(exp_err)
                all_exp_errors.append(exp_err)
                disc_ok = (min_rec >= DISCOVERY_RECALL_FLOOR) and (ari >= DISCOVERY_ARI_FLOOR)
                add_case(
                    exp_name,
                    fam_name,
                    disc_ok,
                    f"min_recall={min_rec:.4f}, ari={ari:.4f}",
                    metrics={
                        "min_recall": round(min_rec, 6),
                        "ari": round(ari, 6),
                        **{AXES[i]: round(float(exp_err[i]), 6) for i in range(5)},
                    },
                )
            except Exception as exc:
                add_case(exp_name, fam_name, False, str(exc))

        # Regime mean cap checks
        if len(regime_errors[regime]) == 6:
            mean_vec = np.mean(regime_errors[regime], axis=0)
            caps = CAPS[regime]
            for i, axis in enumerate(AXES):
                val = float(mean_vec[i])
                cap = float(caps[i])
                ok = val <= cap
                add_case(
                    f"{regime.lower()}_cap_{axis.lower()}",
                    fam_name,
                    ok,
                    f"{val:.6f} <= {cap:.4f} (headroom={(1.0 - val / cap) * 100.0:.2f}%)",
                    metrics={"value": round(val, 6), "cap": cap, "headroom_pct": round((1.0 - val / cap) * 100.0, 2)},
                )
        else:
            for axis in AXES:
                add_case(
                    f"{regime.lower()}_cap_{axis.lower()}",
                    fam_name,
                    False,
                    f"incomplete regime ({len(regime_errors[regime])}/6 experiments completed)",
                )

    # ===== Family 7: pooled_and_resources =====
    pooled_metrics: dict[str, dict] = {}
    if len(all_exp_errors) == 24:
        pooled_vec = np.mean(all_exp_errors, axis=0)
        for i, axis in enumerate(AXES):
            val = float(pooled_vec[i])
            cap = float(CAPS["Pooled"][i])
            ok = val <= cap
            pooled_metrics[axis] = {
                "value": round(val, 6),
                "cap": cap,
                "headroom_pct": round((1.0 - val / cap) * 100.0, 2),
            }
            add_case(
                f"pooled_cap_{axis.lower()}",
                "pooled_and_resources",
                ok,
                f"{val:.6f} <= {cap:.4f} (headroom={(1.0 - val / cap) * 100.0:.2f}%)",
                metrics=pooled_metrics[axis],
            )
    else:
        for axis in AXES:
            add_case(
                f"pooled_cap_{axis.lower()}",
                "pooled_and_resources",
                False,
                f"incomplete suite ({len(all_exp_errors)}/24 experiments completed)",
            )

    ws_after = snapshot_workspace()
    ws_ok = ws_before == ws_after
    add_case(
        "workspace_immutable",
        "pooled_and_resources",
        ws_ok,
        "" if ws_ok else "workspace files modified during verification",
    )

    elapsed = time.monotonic() - t_main
    time_ok = elapsed <= TOTAL_BUDGET_SEC
    add_case(
        "runtime_budget",
        "pooled_and_resources",
        time_ok,
        f"{elapsed:.2f}s <= {TOTAL_BUDGET_SEC:.1f}s",
        metrics={"elapsed_sec": round(elapsed, 3), "budget_sec": TOTAL_BUDGET_SEC},
    )

    verifier_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    worker_rss_mib = runner.max_worker_rss_kib / 1024.0
    combined_rss_mib = verifier_rss_mib + worker_rss_mib
    mem_ok = combined_rss_mib <= MAX_COMBINED_RSS_MIB
    add_case(
        "memory_budget",
        "pooled_and_resources",
        mem_ok,
        f"verifier={verifier_rss_mib:.1f} MiB + worker={worker_rss_mib:.1f} MiB = {combined_rss_mib:.1f} MiB <= {MAX_COMBINED_RSS_MIB:.1f} MiB",
        metrics={
            "verifier_rss_mib": round(verifier_rss_mib, 2),
            "max_worker_rss_mib": round(worker_rss_mib, 2),
            "combined_rss_mib": round(combined_rss_mib, 2),
            "limit_mib": MAX_COMBINED_RSS_MIB,
        },
    )

    # Summarize families and counts
    families: dict[str, dict[str, int]] = {}
    for c in cases:
        f = c["family"]
        if f not in families:
            families[f] = {"total": 0, "pass": 0, "fail": 0}
        families[f]["total"] += 1
        if c["passed"]:
            families[f]["pass"] += 1
        else:
            families[f]["fail"] += 1

    total_n = len(cases)
    pass_n = sum(1 for c in cases if c["passed"])
    fail_n = total_n - pass_n
    reward = 1.0 if (total_n > 0 and fail_n == 0) else 0.0

    summary = {
        "counts": {"total": total_n, "pass": pass_n, "fail": fail_n},
        "families": families,
        "metrics": {
            "elapsed_sec": round(elapsed, 3),
            "combined_rss_mib": round(combined_rss_mib, 2),
            "min_discovery_recall": round(min_recall_global, 6),
            "min_discovery_ari": round(min_ari_global, 6),
            "pooled": pooled_metrics,
        },
        "cases": cases,
    }

    (LOG_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"VERIFIER DONE: pass={pass_n}/{total_n} fail={fail_n} reward={reward:.1f} elapsed={elapsed:.1f}s rss={combined_rss_mib:.1f}MiB")


if __name__ == "__main__":
    main()
