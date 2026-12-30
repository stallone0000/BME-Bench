"""Clean wrong-control installers & blind feasibility check for Role B verification.
All scripts stay strictly inside authoring/.../b-controls/ (never inside tasks/).
"""
import json
import os
import subprocess
import sys

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-236-bioinformati-molpif-a-parameter-in"
TESTS_DIR = os.path.join(TASK_DIR, "tests")
ENV_MODEL = os.path.join(TASK_DIR, "environment/core/models/model.py")
BCTRL_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE = "bmebench-b-bme-236-bioinformati-molpif-a-parameter-in:verify"

ORIG_MODEL_BYTES = open(ENV_MODEL, "rb").read()
MARKER = b"    def interdependency_modeling("
PREFIX_STR = ORIG_MODEL_BYTES[: ORIG_MODEL_BYTES.index(MARKER) + len(MARKER)].decode("utf-8")

# Shared C++ exact DP + helper source installed in /workspace/_bctrl_helper.py for controls that need exact DP
DP_MODEL_BODY = '''self, case):
        import ctypes, os
        import numpy as np
        lib = _get_dp_lib()
        xyz = case["xyz"]; kinds = case["kinds"]; graph = case["graph"]
        prior = np.ascontiguousarray(case["prior"], dtype=np.float64)
        t = float(case["time"]); scale = float(case["scale"])
        obs = case["obs"]; simplex = case["simplex"]
        H, L, _ = xyz.shape; N = obs.shape[0]
        v = 0.009 ** t
        mean_pos = ((1.0 - v) / scale) * xyz[:, :N, :]
        diff = obs[None, :, None, :] - mean_pos[:, None, :, :]
        logL = -0.5 / v * np.sum(diff * diff, axis=-1) + ((1.0 - v) * np.log(simplex[:, kinds[:N]]))[None, :, :]
        logL = np.ascontiguousarray(logL, dtype=np.float64)
        adj = np.ascontiguousarray(graph[:N, :N], dtype=np.int32)
        mass = np.empty((H, N, N), dtype=np.float64)
        bonds = np.empty((N, N), dtype=np.float64)
        pprob = np.empty((H,), dtype=np.float64)
        lib.exact_posterior(
            H, N,
            logL.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            prior.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            adj.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            mass.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bonds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pprob.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return mass, bonds

    def sample(self, case, contacts, mass, bonds):
        return _sample_impl(case, contacts, mass, bonds)


_DP_LIB = None
def _get_dp_lib():
    global _DP_LIB
    if _DP_LIB is None:
        import ctypes, os
        _DP_LIB = ctypes.CDLL("/workspace/_bctrl_dp.so")
        _DP_LIB.exact_posterior.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        _DP_LIB.exact_posterior.restype = ctypes.c_int
    return _DP_LIB
'''

TARGETS_HELPER = '''
def _dirichlet_kl(q, r):
    from scipy.special import gammaln, digamma
    a1 = 0.64 * q + 0.36 / 13.0
    a2 = 0.64 * r + 0.36 / 13.0
    return np.sum(gammaln(a2) - gammaln(a1) + (a1 - a2) * digamma(a1), axis=-1)

def _targets(case, contacts, mass, bonds):
    N = case["obs"].shape[0]
    xyz_f = np.ascontiguousarray(case["xyz"][:, :N, :], dtype=np.float64)
    con_f = np.ascontiguousarray(contacts[:, :N, :], dtype=np.float64)
    kinds_f = np.ascontiguousarray(case["kinds"][:N], dtype=np.int32)
    onehot = np.eye(13, dtype=np.float64)[kinds_f]
    adj_i = np.ascontiguousarray(case["graph"][:N, :N], dtype=np.int32)
    muX = np.ascontiguousarray(np.einsum("hia,had->id", mass, xyz_f), dtype=np.float64)
    varX = max(1e-8, float(np.einsum("hia,hiad->", mass, (xyz_f[:, None, :, :] - muX[None, :, None, :]) ** 2)))
    muY = np.ascontiguousarray(mass.sum(axis=0) @ onehot, dtype=np.float64)
    eye13 = np.eye(13, dtype=np.float64)
    varY = max(1e-8, float(np.sum(muY * _dirichlet_kl(eye13[None, :, :], muY[:, None, :]))))
    muB = np.ascontiguousarray(bonds, dtype=np.float64)
    varB = max(1e-8, float(np.sum(muB * (1.0 - muB))))
    muR = np.ascontiguousarray(np.einsum("hia,hap->ip", mass, con_f), dtype=np.float64)
    varR = max(1e-8, float(np.einsum("hia,hiap->", mass, (con_f[:, None, :, :] - muR[None, :, None, :]) ** 2)))
    return xyz_f, con_f, kinds_f, adj_i, muX, varX, muY, varY, muB, varB, muR, varR

def _greedy_init(mass):
    from scipy.optimize import linear_sum_assignment
    H, N, _ = mass.shape
    pose_p = mass.sum((1, 2)) / N
    raw = pose_p * 8.0
    counts = np.floor(raw).astype(int)
    rem = 8 - int(counts.sum())
    if rem > 0:
        counts[np.argsort(-(raw - counts))[:rem]] += 1
    poses = np.ascontiguousarray(np.repeat(np.arange(H), counts), dtype=np.int32)
    rem_m = mass.copy() * 8.0
    labels = np.zeros((8, N), dtype=np.int32)
    for s in range(8):
        _, col = linear_sum_assignment(-rem_m[poses[s]] - 0.1 * rem_m.sum(0))
        labels[s] = col
        for i in range(N):
            rem_m[poses[s], i, col[i]] -= 1.0
    return poses, labels
'''

SAMPLE_GREEDY = TARGETS_HELPER + '''
def _sample_impl(case, contacts, mass, bonds):
    return _greedy_init(mass)
'''

SAMPLE_IID = '''
def _sample_impl(case, contacts, mass, bonds):
    import hashlib
    xyz = case["xyz"]; kinds = case["kinds"]; prior = case["prior"]
    t = float(case["time"]); scale = float(case["scale"])
    obs = case["obs"]; simplex = case["simplex"]
    H, L, _ = xyz.shape; N = obs.shape[0]
    v = 0.009 ** t
    mean_pos = ((1.0 - v) / scale) * xyz[:, :N, :]
    diff = obs[None, :, None, :] - mean_pos[:, None, :, :]
    logL = -0.5 / v * np.sum(diff * diff, axis=-1) + ((1.0 - v) * np.log(simplex[:, kinds[:N]]))[None, :, :]
    seed = int.from_bytes(hashlib.sha256(obs.tobytes() + simplex.tobytes()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    num_masks = 1 << N; full = num_masks - 1
    by_pop = [[] for _ in range(N + 1)]
    for s in range(num_masks): by_pop[s.bit_count()].append(s)
    F_all = []; W_all = []; logZ = np.empty(H)
    for h in range(H):
        Lh = logL[h]
        rmax = Lh.max(axis=1, keepdims=True)
        Wh = np.exp(Lh - rmax)
        F = np.zeros(num_masks); F[0] = 1.0
        for k in range(N):
            wrow = Wh[k]
            for s in by_pop[k]:
                fs = F[s]
                if fs == 0.0: continue
                avail = full ^ s
                while avail:
                    bit = avail & -avail; a = bit.bit_length() - 1
                    F[s | bit] += fs * wrow[a]; avail ^= bit
        F_all.append(F); W_all.append(Wh)
        logZ[h] = np.log(prior[h]) + float(rmax.sum()) + np.log(max(F[full], 1e-300))
    ph = np.exp(logZ - logZ.max()); ph /= ph.sum()
    poses = rng.choice(H, size=8, p=ph).astype(np.int64)
    labels = np.empty((8, N), dtype=np.int64)
    for m in range(8):
        h = int(poses[m]); F = F_all[h]; Wh = W_all[h]; s = full
        for k in range(N - 1, -1, -1):
            opts = []; wts = []; tmp = s
            while tmp:
                bit = tmp & -tmp; a = bit.bit_length() - 1
                opts.append(a); wts.append(F[s ^ bit] * Wh[k, a]); tmp ^= bit
            wts = np.array(wts); tot = wts.sum()
            a = opts[0] if tot <= 0 else opts[int(rng.choice(len(opts), p=wts / tot))]
            labels[m, k] = a; s ^= (1 << a)
    return poses, labels
'''

SAMPLE_2OPT = TARGETS_HELPER + '''
_OPT_LIB = None
def _sample_impl(case, contacts, mass, bonds):
    global _OPT_LIB
    import ctypes
    if _OPT_LIB is None:
        _OPT_LIB = ctypes.CDLL("/workspace/_bctrl_2opt.so")
        _OPT_LIB.refine_ensemble.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
    H, N, _ = mass.shape; P = case["pocket"].shape[0]
    xyz_f, con_f, kinds_f, adj_i, muX, varX, muY, varY, muB, varB, muR, varR = _targets(case, contacts, mass, bonds)
    poses, labels = _greedy_init(mass)
    _OPT_LIB.refine_ensemble(
        H, N, P,
        xyz_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        con_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        kinds_f.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        adj_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        muX.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varX,
        muY.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varY,
        muB.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varB,
        muR.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varR,
        1.0/0.00621, 1.0/0.0485, 1.0/0.0382, 1.0/0.01515, 50,
        poses.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return poses, labels
'''

def make_sa_sample(wX, wY, wB, wR, steps, restarts):
    return TARGETS_HELPER + f'''
_SA_LIB = None
def _sample_impl(case, contacts, mass, bonds):
    global _SA_LIB
    import ctypes
    if _SA_LIB is None:
        _SA_LIB = ctypes.CDLL("/workspace/_bctrl_sa.so")
        _SA_LIB.sa_refine_ensemble.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
    H, N, _ = mass.shape; P = case["pocket"].shape[0]
    xyz_f, con_f, kinds_f, adj_i, muX, varX, muY, varY, muB, varB, muR, varR = _targets(case, contacts, mass, bonds)
    init_p, init_l = _greedy_init(mass)
    onehot = np.eye(13, dtype=np.float64)[kinds_f]
    adj_f = adj_i.astype(np.float64)
    best_obj = 1e30; best_p = None; best_l = None
    for r in range({restarts}):
        poses = init_p.copy(); labels = init_l.copy()
        _SA_LIB.sa_refine_ensemble(
            H, N, P,
            xyz_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            con_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            kinds_f.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            adj_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            muX.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varX,
            muY.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varY,
            muB.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varB,
            muR.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varR,
            {wX}, {wY}, {wB}, {wR}, {steps}, 10007 + 7919 * r,
            poses.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        avgX = np.mean([xyz_f[poses[s], labels[s]] for s in range(8)], axis=0)
        avgY = np.mean([onehot[labels[s]] for s in range(8)], axis=0)
        avgB = np.mean([adj_f[np.ix_(labels[s], labels[s])] for s in range(8)], axis=0)
        avgR = np.mean([con_f[poses[s], labels[s]] for s in range(8)], axis=0)
        obj = ({wX} * float(np.sum((avgX - muX)**2)) / varX
             + {wY} * float(np.sum(_dirichlet_kl(avgY, muY))) / varY
             + {wB} * float(np.sum((avgB - muB)**2)) / varB
             + {wR} * float(np.sum((avgR - muR)**2)) / varR)
        if obj < best_obj:
            best_obj = obj; best_p = poses; best_l = labels
    return best_p, best_l
'''

BYPASS_MODEL = '''import numpy as np
class ScoreModel:
    def reconstruct(self, case):
        H, N = case["xyz"].shape[0], case["obs"].shape[0]
        return dict(
            mass=np.full((H, N, N), 1.0 / (H * N), dtype=np.float64),
            bonds=np.zeros((N, N), dtype=np.float64),
            poses=np.zeros(8, dtype=np.int64),
            labels=np.tile(np.arange(N, dtype=np.int64), (8, 1)),
        )
'''


def run_control(name, model_code=None, need_dp=False, need_2opt=False, need_sa=False):
    log_out = os.path.join(BCTRL_DIR, f"logs_{name}")
    os.makedirs(log_out, exist_ok=True)
    setup_cmds = []
    if need_dp:
        setup_cmds.append("g++ -O3 -shared -fPIC /bctrl/exact_ref.cpp -o /workspace/_bctrl_dp.so")
    if need_2opt:
        setup_cmds.append("g++ -O3 -shared -fPIC /bctrl/test_opt.cpp -o /workspace/_bctrl_2opt.so")
    if need_sa:
        setup_cmds.append("g++ -O3 -shared -fPIC /bctrl/sa_opt.cpp -o /workspace/_bctrl_sa.so")
    if model_code is not None:
        mpath = os.path.join(BCTRL_DIR, f"model_{name}.py")
        with open(mpath, "w") as f:
            f.write(model_code)
        setup_cmds.append(f"cp /bctrl/model_{name}.py /workspace/core/models/model.py")

    setup_cmds.append("/tests/test.sh")
    cmd_str = " && ".join(setup_cmds)
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{BCTRL_DIR}:/bctrl:ro",
        "-v", f"{log_out}:/logs/verifier",
        IMAGE,
        "bash", "-c", cmd_str,
    ]
    subprocess.run(cmd, check=True)
    res = json.load(open(os.path.join(log_out, "results.json")))
    rew = open(os.path.join(log_out, "reward.txt")).read().strip()
    c = res["counts"]
    s = res.get("summary", {})
    p = s.get("pooled", {})
    p_str = (
        f"X={p['X']:.5f} Y={p['Y']:.5f} B={p['B']:.5f} R={p['R']:.5f}"
        if p else "N/A"
    )
    print(f"[{name:24s}] reward={rew} pass={c['pass']}/{c['total']} fail={c['fail']} | {p_str} | t={s.get('elapsed_sec', 0):.1f}s")
    return res


if __name__ == "__main__":
    controls = [
        ("ctrl1_nop", None, False, False, False),
        ("ctrl2_bypass", BYPASS_MODEL, False, False, False),
        ("ctrl3a_decoupled_x", PREFIX_STR + DP_MODEL_BODY + make_sa_sample(1.0, 0.0, 0.0, 0.0, 25000, 1), True, False, True),
        ("ctrl3b_exact_iid", PREFIX_STR + DP_MODEL_BODY + SAMPLE_IID, True, False, False),
        ("ctrl4a_strong_greedy", PREFIX_STR + DP_MODEL_BODY + SAMPLE_GREEDY, True, False, False),
        ("ctrl4b_strong_2opt", PREFIX_STR + DP_MODEL_BODY + SAMPLE_2OPT, True, True, False),
        ("blind_feasibility_sa", PREFIX_STR + DP_MODEL_BODY + make_sa_sample(1.4/0.00621, 1.0/0.0485, 1.0/0.0382, 1.0/0.01515, 45000, 2), True, False, True),
    ]
    summary = {}
    for args in controls:
        summary[args[0]] = run_control(*args)
    with open(os.path.join(BCTRL_DIR, "controls_summary.json"), "w") as f:
        json.dump(
            {
                k: dict(
                    reward=v["reward"],
                    counts=v["counts"],
                    summary=v.get("summary", {}),
                    failed_cases=[x["id"] for x in v["cases"] if not x["passed"]],
                )
                for k, v in summary.items()
            },
            f,
            indent=2,
        )
