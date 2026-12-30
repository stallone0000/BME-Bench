import ctypes, itertools, os, subprocess, time
import numpy as np
from scipy.special import gammaln, digamma

HERE = os.path.dirname(os.path.abspath(__file__))
SO_PATH = os.path.join(HERE, "libexact_ref.so")
CPP_PATH = os.path.join(HERE, "exact_ref.cpp")

subprocess.check_call(["g++", "-O3", "-march=native", "-shared", "-fPIC", CPP_PATH, "-o", SO_PATH])
lib = ctypes.CDLL(SO_PATH)
lib.exact_posterior.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
lib.exact_posterior.restype = ctypes.c_int

def compute_logL(case):
    xyz = case["xyz"]
    kinds = case["kinds"]
    prior = case["prior"]
    t = float(case["time"])
    scale = float(case["scale"])
    obs = case["obs"]
    simplex = case["simplex"]
    H, L, _ = xyz.shape
    N = obs.shape[0]
    v = 0.009 ** t
    mean_pos = ((1.0 - v) / scale) * xyz[:, :N, :]  # (H, N, 3)
    # diff[h, i, a, :] = obs[i] - mean_pos[h, a]
    diff = obs[None, :, None, :] - mean_pos[:, None, :, :]
    log_pos = -0.5 / v * np.sum(diff * diff, axis=-1)  # (H, N, N)
    free_kinds = kinds[:N]
    log_type = (1.0 - v) * np.log(simplex[:, free_kinds])  # (N, N)
    return log_pos + log_type[None, :, :]

def exact_dp(case):
    logL = np.ascontiguousarray(compute_logL(case), dtype=np.float64)
    prior = np.ascontiguousarray(case["prior"], dtype=np.float64)
    H, N, _ = logL.shape
    adj = np.ascontiguousarray(case["graph"][:N, :N], dtype=np.int32)
    mass = np.empty((H, N, N), dtype=np.float64)
    bonds = np.empty((N, N), dtype=np.float64)
    pprob = np.empty((H,), dtype=np.float64)
    rc = lib.exact_posterior(
        H, N,
        logL.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        prior.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        adj.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        mass.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bonds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pprob.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc == 0
    return mass, bonds, pprob

def brute_force(case):
    logL = compute_logL(case)
    prior = case["prior"]
    H, N, _ = logL.shape
    adj = case["graph"][:N, :N]
    perms = list(itertools.permutations(range(N)))
    logw = []
    states = []
    for h in range(H):
        lp = np.log(prior[h])
        for perm in perms:
            s = lp
            for i, a in enumerate(perm):
                s += logL[h, i, a]
            logw.append(s)
            states.append((h, perm))
    logw = np.array(logw)
    w = np.exp(logw - np.max(logw))
    w /= w.sum()
    mass = np.zeros((H, N, N))
    bonds = np.zeros((N, N))
    for prob, (h, perm) in zip(w, states):
        for i, a in enumerate(perm):
            mass[h, i, a] += prob
            for j, b in enumerate(perm):
                if adj[a, b]:
                    bonds[i, j] += prob
    return mass, bonds

# 1. Verify exactness against brute force on N=2..7 including extreme simplex values!
rng = np.random.default_rng(42)
max_err_m = 0.0
max_err_b = 0.0
for N in range(2, 8):
    for trial in range(5):
        H = int(rng.integers(1, 6))
        L = N + int(rng.integers(1, 10))
        xyz = rng.uniform(-10, 10, size=(H, L, 3))
        xyz[:, N:, :] = xyz[0:1, N:, :]
        kinds = rng.integers(0, 13, size=L)
        g = np.zeros((L, L), dtype=int)
        for a in range(L):
            for b in range(a + 1, L):
                if rng.random() < 0.35:
                    g[a, b] = g[b, a] = 1
        prior = rng.dirichlet(np.ones(H))
        t = rng.uniform(0.04, 0.32)
        scale = rng.uniform(1.5, 4.0)
        v = 0.009 ** t
        h_star = rng.choice(H, p=prior)
        A_star = rng.permutation(N)
        obs = ((1 - v) / scale) * xyz[h_star, A_star] + np.sqrt(v) * rng.standard_normal((N, 3))
        simplex = np.empty((N, 13))
        for i in range(N):
            alpha = np.full(13, v / 13.0)
            alpha[kinds[A_star[i]]] += 1.0 - v
            s = rng.dirichlet(alpha)
            s = np.maximum(s, 1e-300)
            s /= s.sum()
            simplex[i] = s
        if trial == 0:
            # Extreme tiny values test
            simplex[:, :] = 1e-250
            for i in range(N):
                simplex[i, kinds[A_star[i]]] = 1.0
            simplex /= simplex.sum(axis=1, keepdims=True)
        case = dict(xyz=xyz, kinds=kinds, graph=g, pocket=rng.uniform(-10, 10, size=(5, 3)),
                    prior=prior, time=np.array(t), scale=np.array(scale), obs=obs, simplex=simplex)
        m_dp, b_dp, _ = exact_dp(case)
        m_bf, b_bf = brute_force(case)
        max_err_m = max(max_err_m, np.max(np.abs(m_dp - m_bf)))
        max_err_b = max(max_err_b, np.max(np.abs(b_dp - b_bf)))

print(f"Brute-force check (N=2..7, 30 cases): max_err_mass={max_err_m:.3e}, max_err_bonds={max_err_b:.3e}")

# 2. Benchmark speed at N=14, H=5!
N, L, H = 14, 40, 5
t0 = time.perf_counter()
n_bench = 50
for trial in range(n_bench):
    xyz = rng.uniform(-10, 10, size=(H, L, 3))
    kinds = rng.integers(0, 13, size=L)
    g = np.zeros((L, L), dtype=int)
    for a in range(N - 1):
        g[a, a + 1] = g[a + 1, a] = 1
    g[0, 5] = g[5, 0] = 1
    g[3, 9] = g[9, 3] = 1
    prior = rng.dirichlet(np.ones(H))
    case = dict(xyz=xyz, kinds=kinds, graph=g, pocket=rng.uniform(-10, 10, size=(10, 3)),
                prior=prior, time=np.array(0.18), scale=np.array(2.5),
                obs=rng.standard_normal((N, 3)),
                simplex=np.full((N, 13), 1.0 / 13.0))
    m_dp, b_dp, _ = exact_dp(case)
dt = time.perf_counter() - t0
print(f"Speed benchmark (N=14, H=5): {dt/n_bench*1000:.2f} ms/case ({dt/n_bench*2016:.1f} s for 2016 max-size cases)")
