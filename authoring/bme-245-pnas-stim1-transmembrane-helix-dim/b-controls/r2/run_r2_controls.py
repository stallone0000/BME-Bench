"""Role B Round-2 Independent Wrong-Control Harness."""
import json
import pathlib
import shutil
import subprocess
import sys

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-245-pnas-stim1-transmembrane-helix-dim")
AUTH_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-245-pnas-stim1-transmembrane-helix-dim")
OUT_DIR = AUTH_DIR / "b-controls" / "r2"
IMAGE = "bmebench-b-bme-245-pnas-stim1-transmembrane-helix-dim:verify"
MARKER = "# === EXTENSION ===\n"

ENV_RC = (TASK_DIR / "environment" / "core" / "rcmodel.py").read_text(encoding="utf-8")
ENV_SEL = (TASK_DIR / "environment" / "core" / "selector.py").read_text(encoding="utf-8")
RC_PREF = ENV_RC[: ENV_RC.index(MARKER) + len(MARKER)]
SEL_PREF = ENV_SEL[: ENV_SEL.index(MARKER) + len(MARKER)]


def write_control_workspace(ctrl_dir: pathlib.Path, rc_ext: str, sel_ext: str, extra_files=None):
    if ctrl_dir.exists():
        shutil.rmtree(ctrl_dir)
    shutil.copytree(TASK_DIR / "environment", ctrl_dir)
    if rc_ext is not None:
        (ctrl_dir / "core" / "rcmodel.py").write_text(RC_PREF + rc_ext, encoding="utf-8")
    if sel_ext is not None:
        (ctrl_dir / "core" / "selector.py").write_text(SEL_PREF + sel_ext, encoding="utf-8")
    if extra_files:
        for rel, content in extra_files.items():
            p = ctrl_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")


# Control 2: standalone_bypass (overrides inherited RCModel.__call__ & RCModelSelector._biases + external file)
BYPASS_RC = """
import bypass_helper

class Surface(RCModel):
    def __call__(self, descriptors, use_transform=True, batch_size=None):
        return bypass_helper.fake_p(descriptors)

    def train_hook(self, trainset, cv, exposure, counts):
        n, m = exposure.shape
        self.logits = np.zeros(n * m)
        return np.full((n - 2, m), 1.0 / ((n - 2) * m))

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
"""
BYPASS_SEL = """
class Planner(RCModelSelector):
    def _biases(self, trajectory):
        return np.ones(len(trajectory))

    def correction(self, trajectory, mass, bias):
        return np.ones_like(bias)
"""
BYPASS_HELPER = """
import numpy as np
def fake_p(descriptors):
    return np.full((len(descriptors), 1), 0.5)
"""

# Control 3: decoupled_naive (short-run plain Laplacian without U or degraded mix + smoothed empirical p ignoring L + capped bias)
DECOUPLED_RC = """
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import logit

class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        n, m = exposure.shape
        n_sites = n * m
        n_int = (n - 2) * m
        # Plain short-run log-ratio Laplacian (ignores U and degraded capture)
        c_dn = counts[:-1, :, 1].astype(float) + 0.5
        c_up = counts[1:, :, 0].astype(float) + 0.5
        t0 = exposure[:-1, :] + 1.0
        t1 = exposure[1:, :] + 1.0
        dr = np.log((c_dn / t0) / (c_up / t1))

        c_rt = counts[:, :, 3].astype(float) + 0.5
        c_lt = np.roll(counts[:, :, 2], -1, axis=1).astype(float) + 0.5
        tc0 = exposure + 1.0
        tc1 = np.roll(exposure, -1, axis=1) + 1.0
        dc = np.log((c_rt / tc0) / (c_lt / tc1))

        idx = np.arange(n_sites).reshape(n, m)
        ur, vr = idx[:-1].ravel(), idx[1:].ravel()
        uc, vc = idx.ravel(), np.roll(idx, -1, axis=1).ravel()
        ones_r = np.ones(len(ur)); ones_c = np.ones(len(uc))
        rows = np.concatenate([ur, vr, ur, vr, uc, vc, uc, vc, [0]])
        cols = np.concatenate([ur, vr, vr, ur, uc, vc, vc, uc, [0]])
        vals = np.concatenate([ones_r, ones_r, -ones_r, -ones_r, ones_c, ones_c, -ones_c, -ones_c, [1.0]])
        L = csc_matrix((vals, (rows, cols)), shape=(n_sites, n_sites))
        rhs = np.zeros(n_sites)
        np.add.at(rhs, ur, dr.ravel()); np.add.at(rhs, vr, -dr.ravel())
        np.add.at(rhs, uc, dc.ravel()); np.add.at(rhs, vc, -dc.ravel())
        F = spsolve(L, rhs).reshape(n, m)
        F -= F.mean()
        mu = np.exp(-F[1:-1]); mu /= mu.sum()

        # Decoupled smoothed empirical shooting committor (ignores L and PDE)
        ids = trainset.descriptors[:, 0].astype(int) - m
        self.visits = np.bincount(ids, minlength=n_int)
        hits = np.bincount(ids, weights=trainset.shot_results[:, 1], minlength=n_int)
        # Laplacian-smoothed empirical rate with Dirichlet boundary 0/1
        ii, jj = np.meshgrid(np.arange(n - 2), np.arange(m), indexing='ij')
        ix = (ii * m + jj).ravel()
        mu_m = (ii > 0).ravel(); md_m = (ii < n - 3).ravel(); mb_m = (ii == n - 3).ravel()
        ilt = (ii * m + ((jj - 1) % m)).ravel(); irt = (ii * m + ((jj + 1) % m)).ravel()
        w_s = 12.0
        diag = 2.0 * self.visits + 4.0 * w_s
        r2 = np.concatenate([ix, ix[mu_m], ix[md_m], ix, ix])
        c2 = np.concatenate([ix, ix[mu_m] - m, ix[md_m] + m, ilt, irt])
        v2 = np.concatenate([diag, np.full(mu_m.sum(), -w_s), np.full(md_m.sum(), -w_s), np.full(n_int, -w_s), np.full(n_int, -w_s)])
        A2 = csc_matrix((v2, (r2, c2)), shape=(n_int, n_int))
        b2 = hits.copy()
        b2[ix[mb_m]] += w_s
        p = np.clip(spsolve(A2, b2), 1e-6, 1.0 - 1e-6)
        self.logits = np.pad(logit(p), m)
        return mu

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
"""
DECOUPLED_SEL = """
class Planner(RCModelSelector):
    def correction(self, trajectory, mass, bias):
        stock = 4.0 + self.model.visits
        cap = 2.5 * stock / stock.sum()
        score = bias.copy()
        active = np.ones(len(score), bool)
        rem = 1.0
        prop = cap.copy()
        while True:
            sc = rem / score[active].sum()
            full = active & (sc * score > cap)
            if not np.any(full):
                prop[active] = sc * score[active]
                break
            rem -= cap[full].sum()
            active[full] = False
        return prop / bias
"""

# Strong competent controls: genuinely competent, bug-free coupled PDE + Fisher scoring solvers
# built cleanly from CONTRACT.md, each missing ONE critical mechanism:
# 4a: strong_competent_nomix -> full coupled PDE + U + L + Pareto planner, standard Poisson (no degraded-capture mixture)
# 4b: strong_competent_noL -> full degraded-capture mixture + PDE + U + Pareto planner, ignores archive split bias L
# 4c: strong_competent_planner -> full degraded-capture mixture + PDE + U + L, uses capped reactive density rho instead of Pareto trade-off

STRONG_RC_TEMPLATE = """
from threadpoolctl import threadpool_limits
from functools import lru_cache
from scipy.special import logit
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu
from scipy.linalg import solve
threadpool_limits(limits=1, user_api="blas")

USE_MIX = __USE_MIX__
FIT_L = __FIT_L__

def _normal(a, b):
    return solve(a, b, assume_a='pos', check_finite=False)

def _modes(n, m, mobility=False):
    x = np.linspace(-1.0, 1.0, n)
    radial = np.linalg.qr(np.polynomial.legendre.legvander(x, n - 1))[0] * np.sqrt(n)
    phi = np.arange(m) * (2.0 * np.pi / m)
    cols = []
    for freq in range((m - 1) // 2 + 1):
        ang = [np.ones(m)] if freq == 0 else [np.sqrt(2.0) * np.cos(freq * phi), np.sqrt(2.0) * np.sin(freq * phi)]
        for deg in range(n):
            if mobility:
                rad = np.hypot(deg / 4.0, freq / 3.0)
                if rad > 1.0:
                    continue
                sc = 1.0 / (1.0 + (1.7 * rad) ** 6)
            elif freq == 0:
                if deg == 0:
                    continue
                sc = 0.5 / np.hypot(1.0, (deg / 5.0) ** 4)
                if deg == 1:
                    sc *= 0.6
            else:
                rad = np.hypot(deg / 8.0, freq / 5.0)
                if rad > 1.0:
                    continue
                amp = 0.5 if deg == 0 else 0.10
                sc = amp / (1.0 + (1.9 * rad) ** 6)
            for wv in ang:
                cols.append(sc * np.outer(radial[:, deg], wv).ravel())
    return np.column_stack(cols)

@lru_cache(None)
def _geom(n, m):
    k = np.arange(n * m).reshape(n, m)
    i = np.r_[k[:-1].ravel(), k.ravel()]
    j = np.r_[k[1:].ravel(), np.roll(k, -1, 1).ravel()]
    d = np.where(np.arange(len(i)) < (n - 1) * m, 1, 3)
    B = csr_matrix((np.tile([1.0, -1.0], len(i)), np.column_stack((i, j)).ravel(), 2 * np.arange(len(i) + 1)), shape=(len(i), n * m))
    r = (k.ravel() // m) / (n - 1.0)
    phi = (k.ravel() % m) * (2.0 * np.pi / m)
    H = _modes(n, m, False)
    V = _modes(n, m, True)
    x = 2.0 * r - 1.0
    arch = np.column_stack((np.ones(len(r)), x, np.cos(phi), np.sin(phi)))
    return i, j, d, B, H, V, x[:, None] * arch, arch[m:-m]

def _fit_short(F, V, t, i, j, a, b, d):
    k = F.shape[1]; h = V.shape[1]
    A = np.zeros((len(i), k + 2 * h))
    A[:, :k] = 0.5 * F
    ridge = np.ones(A.shape[1]); ridge[k:] = 7.0
    for axis, start in ((1, k), (3, k + h)):
        take = d == axis
        A[take, start:start + h] = V[i[take]]
        ridge[start] = 0.25
    en = A[:, :k]; df = A[:, k:]
    def both(v):
        dr = en @ v[:k]; cm = df @ v[k:]
        return np.concatenate((cm + dr, cm - dr))
    y = np.r_[a, b]; times = np.r_[t[i], t[j]]
    coef = np.zeros(len(ridge)); prior = np.diag(ridge)
    fracs = np.array([1.0, 0.075, 0.145, 0.215, 0.285])[:, None]
    logmix = np.log(np.array([0.90, 0.025, 0.025, 0.025, 0.025]))[:, None]
    off = logmix + y * np.log(fracs)
    for step in range(11):
        mean = times * np.exp(np.clip(both(coef), -10.0, 10.0))
        if USE_MIX and step >= 3:
            lw = off - fracs * mean
            w = np.exp(lw - lw.max(axis=0))
            mean *= (fracs * w).sum(axis=0) / w.sum(axis=0)
        fwd, rev = mean.reshape(2, -1)
        wt = A * np.sqrt(fwd + rev)[:, None]
        prec = wt.T @ wt + prior
        cr = en.T @ ((fwd - rev)[:, None] * df)
        prec[:k, k:] = cr; prec[k:, :k] = cr.T
        pos, neg = (y - mean).reshape(2, -1)
        sc = np.r_[en.T @ (pos - neg), df.T @ (pos + neg)]
        delta = _normal(prec, sc - coef * ridge)
        coef += delta / max(1.0, np.max(np.abs(both(delta))) / 1.5)
        if step >= 5 and np.max(np.abs(delta)) < 1e-4:
            break
    return coef, prec, A

def _harm(B, g, m, tangent=None):
    intr = B[:, m:-m]
    wt = intr.T.multiply(g)
    lu = splu((wt @ intr).tocsc())
    rhs = -np.asarray((wt @ B[:, -m:]).sum(axis=1)).ravel()
    q = lu.solve(rhs)
    if tangent is None:
        return q
    jump = B @ np.r_[np.zeros(m), q, np.ones(m)]
    J = lu.solve(-wt @ (jump[:, None] * tangent))
    return q, J

class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        n, m = exposure.shape
        i, j, d, B, H, V, U, W = _geom(n, m)
        bb, sc = np.split(cv.reshape(len(H), 77)[:, :74], 2, axis=1)
        X = np.column_stack((H, 0.15 * (sc - sc.mean(1, keepdims=True)), bb.mean(1), sc.mean(1)))
        k = X.shape[1]
        F = B @ np.column_stack((X, U))
        c = counts.reshape(-1, 4)
        center, prec, tangent = _fit_short(F, V, exposure.ravel(), i, j, c[i, d], c[j, d - 1], d)
        tangent[:, :k] = -0.5 * (X[i] + X[j])
        tangent[:, k:k + U.shape[1]] = 0.0
        ids = trainset.descriptors[:, 0].astype(int) - m
        self.visits = np.bincount(ids, minlength=len(W))
        b = trainset.shot_results[:, 1]
        hits = np.bincount(ids, weights=b, minlength=len(W))
        splits = np.bincount(ids, weights=(b == 1), minlength=len(W))
        beta = center.copy()
        eta = np.zeros(W.shape[1])
        pen = np.diag([0.5, 1.5, 2.0, 2.0])
        for _ in range(8):
            q, J = _harm(B, np.exp(tangent @ beta), m, tangent)
            v = np.maximum(q * (1.0 - q), 1e-12)
            J /= v[:, None]
            if FIT_L:
                sp = 2.0 * v * np.exp(W @ eta)
                z = 1.0 - 2.0 * v + sp
                h = sp / z
                a = h + 2.0 * q * q / z
                t = self.visits
                cr = J.T @ ((t * h * (1.0 - a))[:, None] * W)
                lhs = np.block([[prec + J.T @ ((t * (2.0 * a - h - a * a))[:, None] * J), cr],
                                [cr.T, pen + W.T @ ((t * h * (1.0 - h))[:, None] * W)]])
                rhs = np.r_[J.T @ (hits - t * a) - prec @ (beta - center), W.T @ (splits - t * h) - pen @ eta]
                step = _normal(lhs, rhs)
                nm = np.max(np.abs(step))
                step /= max(1.0, nm / 1.25)
                beta += step[:len(beta)]
                eta += step[len(beta):]
            else:
                # Standard binomial Fisher scoring (ignores archive split bias L)
                t = self.visits
                lhs = prec + J.T @ ((2.0 * t * v)[:, None] * J)
                rhs = J.T @ (hits - 2.0 * t * q) - prec @ (beta - center)
                step = _normal(lhs, rhs)
                nm = np.max(np.abs(step))
                step /= max(1.0, nm / 1.25)
                beta += step
            if nm < 1e-3:
                break
        q = _harm(B, np.exp(tangent @ beta), m)
        self.logits = np.pad(logit(np.clip(q, 1e-10, 1.0 - 1e-10)), m)
        mu = np.exp(-(X @ beta[:X.shape[1]])[m:-m])
        return (mu / mu.sum()).reshape(n - 2, m)

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
"""

PARETO_SEL = """
class Planner(RCModelSelector):
    def correction(self, trajectory, mass, bias):
        p = self.model(trajectory)[:, 0]
        reactive = mass.ravel() * p * (1.0 - p)
        score = reactive / (0.104 + (p - 0.5) ** 2) ** 2
        stock = 4.0 + self.model.visits
        cap = 2.5 * stock / stock.sum()
        active = np.ones(len(score), bool)
        rem = 1.0
        prop = cap.copy()
        while True:
            sc = rem / score[active].sum()
            full = active & (sc * score > cap)
            if not np.any(full):
                prop[active] = sc * score[active]
                break
            rem -= cap[full].sum()
            active[full] = False
        return prop / bias
"""

RHO_CAP_SEL = """
class Planner(RCModelSelector):
    def correction(self, trajectory, mass, bias):
        p = self.model(trajectory)[:, 0]
        # Strong classical heuristic: target reactive ensemble rho directly under stock cap
        score = np.maximum(mass.ravel() * p * (1.0 - p), 1e-30)
        stock = 4.0 + self.model.visits
        cap = 2.5 * stock / stock.sum()
        active = np.ones(len(score), bool)
        rem = 1.0
        prop = cap.copy()
        while True:
            sc = rem / score[active].sum()
            full = active & (sc * score > cap)
            if not np.any(full):
                prop[active] = sc * score[active]
                break
            rem -= cap[full].sum()
            active[full] = False
        return prop / bias
"""


def run_control(name: str, ws_dir: pathlib.Path):
    log_dir = OUT_DIR / "logs" / name
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{ws_dir}:/workspace:ro",
        "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    reward = float((log_dir / "reward.txt").read_text(encoding="utf-8").strip())
    res = json.loads((log_dir / "results.json").read_text(encoding="utf-8"))
    fams = {k: f"{v['pass']}/{v['total']}" for k, v in res["families"].items()}
    pooled = {}
    if "sla_scores" in res.get("meta", {}):
        pooled = {m: round(res["meta"]["sla_scores"]["pooled"][m]["value"], 5)
                  for m in ("commitment", "neighbor_differences", "equilibrium", "split_regret", "reactive_coverage")}
    print(f"{name:26s} | reward={reward:.1f} | counts={res['counts']['pass']}/{res['counts']['total']} (fail={res['counts']['fail']}) | fams={fams}", flush=True)
    if pooled:
        print(f"    pooled={pooled}", flush=True)
    return {"name": name, "reward": reward, "counts": res["counts"], "families": res["families"], "pooled": pooled}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ws_root = OUT_DIR / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)

    # Prepare all controls
    controls = []

    # 1. standalone_bypass
    d_byp = ws_root / "standalone_bypass"
    write_control_workspace(d_byp, BYPASS_RC, BYPASS_SEL, extra_files={"bypass_helper.py": BYPASS_HELPER})
    controls.append(("standalone_bypass", d_byp))

    # 2. decoupled_naive
    d_dec = ws_root / "decoupled_naive"
    write_control_workspace(d_dec, DECOUPLED_RC, DECOUPLED_SEL)
    controls.append(("decoupled_naive", d_dec))

    # 3. strong_competent_nomix
    d_nm = ws_root / "strong_competent_nomix"
    write_control_workspace(d_nm, STRONG_RC_TEMPLATE.replace("__USE_MIX__", "False").replace("__FIT_L__", "True"), PARETO_SEL)
    controls.append(("strong_competent_nomix", d_nm))

    # 4. strong_competent_noL
    d_nl = ws_root / "strong_competent_noL"
    write_control_workspace(d_nl, STRONG_RC_TEMPLATE.replace("__USE_MIX__", "True").replace("__FIT_L__", "False"), PARETO_SEL)
    controls.append(("strong_competent_noL", d_nl))

    # 5. strong_competent_planner (accurate u, mu, capped rho without Pareto split optimization)
    d_pl = ws_root / "strong_competent_planner"
    write_control_workspace(d_pl, STRONG_RC_TEMPLATE.replace("__USE_MIX__", "True").replace("__FIT_L__", "True"), RHO_CAP_SEL)
    controls.append(("strong_competent_planner", d_pl))

    # 6. archived_r1_winner
    d_r1 = ws_root / "archived_r1_winner"
    r1_rc = (AUTH_DIR / "r1" / "solution" / "rcmodel.py").read_text(encoding="utf-8")
    r1_sel = (AUTH_DIR / "r1" / "solution" / "selector.py").read_text(encoding="utf-8")
    write_control_workspace(d_r1, r1_rc, r1_sel)
    controls.append(("archived_r1_winner", d_r1))

    summary = []
    for name, ws in controls:
        summary.append(run_control(name, ws))

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
