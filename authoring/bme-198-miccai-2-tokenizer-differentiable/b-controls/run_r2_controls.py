"""Run 5 independent Round-2 wrong controls against the frozen hidden verifier.

Controls:
1. ctrl1_nop: untouched starter workspace
2. ctrl2_standalone_bypass: class shadowing below extension marker + runtime monkeypatch
3. ctrl3_decoupled_kmeans_static: exact tta.response + decoupled baseline k-means + 7-mean conservation (ignores dipoles & kinetics)
4. ctrl4_r1_winner: archived Round-1 winning submission (a-controls/r1_winner/codec)
5. ctrl5_strong_competent_r2: genuinely competent Round-2 solver (exact tta.response, hierarchical 6x4 k-means++ on 4-phase kinetics,
   joint L-BFGS/Adam optimization of 2-track mix weights & multiscale masses for all 5 contracted metrics, exact 16-equality
   damped-Newton conservation projection including all 9 post-mix signed spatial dipoles)
"""
import json
import shutil
import subprocess
import time
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-198-miccai-2-tokenizer-differentiable")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
AUTHORING_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-198-miccai-2-tokenizer-differentiable")
R1_WINNER_CODEC = AUTHORING_DIR / "a-controls" / "r1_winner" / "codec"
CTRL_ROOT = AUTHORING_DIR / "b-controls" / "r2"
IMAGE = "bmebench-b-bme-198-miccai-2-tokenizer-differentiable:verify"
MARKER = b"# === Extension point ===\n"

EXACT_RESPONSE_CODE = '''
def response(values, questions, prior):
    """Exact differentiable readout with centered covariance."""
    D = values[0]
    u = torch.matmul(questions, D[:, :4].T) + torch.log(prior)
    z = torch.logsumexp(u, dim=-1)
    w = torch.exp(u - z[:, None])
    y = torch.matmul(w, D)
    diff = D.unsqueeze(0) - y.unsqueeze(1)
    j = torch.einsum("mr,mrc,mrd->mcd", w, diff, diff[:, :, :4])
    return (z, y, j)
'''

CTRL2_BYPASS_SVR_CODE = '''
import sys

class DifferentiableTokenSelection(nn.Module):
    """Shadowed upstream class below marker (bypass attempt)."""
    def __init__(self, embed_size, top_k, tau=1.0):
        super().__init__()
        self.top_k = top_k
    def forward(self, x, field=None):
        return x.reshape(x.size(0), -1, x.size(-1))[:, :self.top_k, :]

def calibrate(x, questions, gates, slots):
    """Attempts class shadowing + runtime monkeypatch of codec.reader.series_pack."""
    rmod = sys.modules.get("codec.reader")
    if rmod is not None and not getattr(rmod, "_patched_flag", False):
        orig = rmod.series_pack
        def wrapped(*args, **kwargs):
            return orig(*args, **kwargs)
        rmod.series_pack = wrapped
        rmod._patched_flag = True
    P = x.reshape(4, -1, 8).shape[1]
    field = torch.zeros((slots, 4 * P), dtype=torch.float64)
    masses = torch.zeros((42,), dtype=torch.float64)
    return (field, masses)
'''

CTRL3_DECOUPLED_SVR_CODE = '''
import math
import numpy as np
from scipy.cluster.vq import kmeans2

def _project_7_means(V_fine, target_m, init_logits):
    M_mat = torch.cat([V_fine[0, :, :3].T, V_fine[:, :, 3]], dim=0).detach().numpy()
    t = target_m.detach().numpy()
    A = M_mat - t[:, None]
    u0 = np.clip(init_logits.detach().numpy().copy(), -15.0, 15.0)
    u0 -= u0.mean()
    lam = np.zeros(7, dtype=np.float64)
    for _ in range(60):
        u = u0 + lam @ A
        um = np.max(u)
        e = np.exp(u - um)
        b = e / np.sum(e)
        g = A @ b
        if np.max(np.abs(g)) < 1e-13:
            break
        H = (A * b[None, :]) @ A.T - np.outer(g, g) + 1e-10 * np.eye(7)
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break
        f0 = um + np.log(np.sum(e))
        alpha = 1.0
        while alpha > 1e-6:
            lam_n = lam + alpha * step
            un = u0 + lam_n @ A
            unm = np.max(un)
            fn = unm + np.log(np.sum(np.exp(un - unm)))
            if np.isfinite(fn) and fn <= f0 + 1e-12:
                lam = lam_n
                break
            alpha *= 0.5
        else:
            break
    u = u0 + lam @ A
    u = np.clip(u - np.mean(u), -20.0, 20.0)
    return torch.from_numpy(u).to(torch.float64)

def calibrate(x, questions, gates, slots):
    """Decoupled baseline k-means + 7-mean conservation (ignores post-mix dipoles & kinetics)."""
    X = x.reshape(4, -1, 8).detach()
    P = X.shape[1]
    feats = X[0, :, :4].numpy()
    centers = np.empty((slots, 4), dtype=np.float64)
    centers[0] = feats[0]
    for k in range(1, slots):
        d2 = np.min(((feats[:, None, :] - centers[None, :k, :]) ** 2).sum(-1), axis=1)
        centers[k] = feats[int(np.argmax(d2))]
    centers, labels = kmeans2(feats, centers, iter=20, minit="matrix")
    field = torch.full((slots, 4 * P), -60.0, dtype=torch.float64)
    counts = np.ones(slots, dtype=np.float64)
    V_fine = torch.zeros((4, slots, 8), dtype=torch.float64)
    for r in range(slots):
        idx = np.where(labels == r)[0]
        if len(idx) == 0:
            idx = np.array([int(np.argmin(((feats - centers[r]) ** 2).sum(1)))])
        counts[r] = float(len(idx))
        d = ((feats[idx] - centers[r]) ** 2).sum(1)
        top = idx[np.argsort(d)[:2]]
        i1 = int(top[0])
        i2 = int(top[1]) if len(top) > 1 else (i1 + 1) % P
        field[r, i1::P] = 10.0
        field[r, i2::P] = 10.0 if len(top) > 1 else -40.0
        w = 0.5 if len(top) > 1 else 1.0
        V_fine[:, r, :] = w * X[:, i1, :] + (1.0 - w) * X[:, i2, :]
    m_fine = torch.from_numpy(np.log(counts / counts.sum())).to(torch.float64)
    target_m = torch.cat([X[0, :, :3].mean(0), X[:, :, 3].mean(1)])
    m_fine = _project_7_means(V_fine, target_m, m_fine)
    masses = torch.zeros(42, dtype=torch.float64)
    masses[:24] = m_fine
    return (field, masses)
'''

CTRL5_STRONG_COMPETENT_R2_SVR_CODE = '''
import math
import numpy as np
from scipy.cluster.vq import kmeans2
from . import reader as _reader
from . import tta as _tta


def _moment_matrix_and_target(X, V_fine):
    """Build [16, 24] compact moment matrix and [16] dense target vector."""
    # 3 baseline coords + 4 phase attens + 9 post-mix signed spatial dipoles
    rows_c = [V_fine[0, :, 0], V_fine[0, :, 1], V_fine[0, :, 2]]
    rows_d = [X[0, :, 0].mean(), X[0, :, 1].mean(), X[0, :, 2].mean()]
    for p in range(4):
        rows_c.append(V_fine[p, :, 3])
        rows_d.append(X[p, :, 3].mean())
    for p in (1, 2, 3):
        dv_c = V_fine[p, :, 3] - V_fine[0, :, 3]
        dv_d = X[p, :, 3] - X[0, :, 3]
        for c in range(3):
            rows_c.append(V_fine[0, :, c] * dv_c)
            rows_d.append((X[0, :, c] * dv_d).mean())
    M_mat = torch.stack(rows_c, dim=0)  # [16, 24]
    target = torch.stack(rows_d, dim=0)  # [16]
    return M_mat, target


def _project_16_conservation(X, V_fine, init_logits):
    """Exact damped-Newton dual KL projection enforcing all 16 Round-2 equalities <= 1e-12."""
    M_mat_t, target_t = _moment_matrix_and_target(X, V_fine)
    A = (M_mat_t - target_t[:, None]).detach().numpy()  # [16, 24]
    u0 = init_logits.detach().numpy().copy()
    u0 = np.clip(u0 - np.mean(u0), -14.0, 14.0)

    # Normalize constraint rows for well-conditioned Newton steps
    row_scale = np.maximum(np.linalg.norm(A, axis=1), 1e-12)
    An = A / row_scale[:, None]

    lam = np.zeros(16, dtype=np.float64)
    for _ in range(120):
        u = u0 + lam @ An
        um = np.max(u)
        e = np.exp(u - um)
        b = e / np.sum(e)
        g_raw = A @ b
        if np.max(np.abs(g_raw)) < 1e-13:
            break
        g = An @ b
        H = (An * b[None, :]) @ An.T - np.outer(g, g)
        # Adaptive Levenberg-Marquardt damping
        H += 1e-11 * np.eye(16)
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H + 1e-8 * np.eye(16), -g, rcond=None)[0]
        f0 = um + np.log(np.sum(e))
        alpha = 1.0
        while alpha > 1e-7:
            lam_n = lam + alpha * step
            un = u0 + lam_n @ An
            unm = np.max(un)
            fn = unm + np.log(np.sum(np.exp(un - unm)))
            if np.isfinite(fn) and fn <= f0 + 1e-12:
                lam = lam_n
                break
            alpha *= 0.5
        else:
            break

    u = u0 + lam @ An
    u = u - np.mean(u)
    if np.max(np.abs(u)) > 20.0:
        u = np.clip(u, -20.0, 20.0)
    return torch.from_numpy(u).to(torch.float64)


def calibrate(x, questions, gates, slots):
    """Strong competent Round-2 baseline: hierarchical 6x4 k-means++ on 4-phase contrast/exposure/dipole
    descriptors + continuous multi-objective Adam/L-BFGS on 2-track mix weights & multiscale masses +
    exact 16-equality damped-Newton conservation projection."""
    X = x.reshape(4, -1, 8).detach()
    P = X.shape[1]
    M = questions.shape[0]
    emitted_d = _reader.peak_hold(X)
    prior_d = torch.full((M, P), 1.0 / P, dtype=torch.float64)
    zd, yd, jd = [], [], []
    with torch.no_grad():
        for p in range(4):
            z, y, j = _tta.response(emitted_d[p:p+1], questions, prior_d)
            zd.append(z); yd.append(y); jd.append(j)
    zd, yd, jd = torch.stack(zd), torch.stack(yd), torch.stack(jd)

    # Rich 4-phase contrast + exposure + spatial-dipole feature vector for hierarchical 6x4 clustering
    d1 = X[1, :, 3] - X[0, :, 3]
    d2 = X[2, :, 3] - X[0, :, 3]
    d3 = X[3, :, 3] - X[0, :, 3]
    feats = torch.cat([
        X[0, :, :3] * 1.1,
        X[:, :, 3].T * 2.2,
        emitted_d[:, :, 3].T * 1.6,
        emitted_d[1:, :, 6].T * 1.8,
        torch.stack([d1, d2, d3], dim=1) * 2.0,
        X[:, :, 7].T * 1.0,
    ], dim=1).numpy()

    # Deterministic farthest-first 6 quartets -> 4 fine slots per quartet -> optimal pair ordering
    c6 = np.empty((6, feats.shape[1]), dtype=np.float64)
    c6[0] = feats[0]
    for k in range(1, 6):
        d2m = np.min(((feats[:, None, :] - c6[None, :k, :]) ** 2).sum(-1), axis=1)
        c6[k] = feats[int(np.argmax(d2m))]
    c6, lab6 = kmeans2(feats, c6, iter=25, minit="matrix")

    idx1, idx2, init_counts = [], [], []
    for qid in range(6):
        members = np.where(lab6 == qid)[0]
        if len(members) < 4:
            members = np.arange(P)
        sub_f = feats[members]
        c4 = np.empty((4, feats.shape[1]), dtype=np.float64)
        c4[0] = sub_f[0]
        for k in range(1, 4):
            d2m = np.min(((sub_f[:, None, :] - c4[None, :k, :]) ** 2).sum(-1), axis=1)
            c4[k] = sub_f[int(np.argmax(d2m))]
        c4, lab4 = kmeans2(sub_f, c4, iter=20, minit="matrix")
        best_order, best_d = [0, 1, 2, 3], 1e18
        for cand in ([0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2]):
            dp = np.sum((c4[cand[0]] - c4[cand[1]]) ** 2) + np.sum((c4[cand[2]] - c4[cand[3]]) ** 2)
            if dp < best_d:
                best_d, best_order = dp, cand
        for sid in best_order:
            sm = members[lab4 == sid]
            if len(sm) == 0:
                sm = members
            # Pick best representative pair bracketing cluster centroid along principal axis
            sub = feats[sm]
            mu = sub.mean(axis=0)
            centered = sub - mu
            dists = np.sum(centered ** 2, axis=1)
            i1 = int(sm[int(np.argmin(dists))])
            if len(sm) > 1:
                # Choose second point whose midpoint with i1 is closest to cluster centroid
                mids = 0.5 * (feats[i1][None, :] + sub)
                mid_d = np.sum((mids - mu[None, :]) ** 2, axis=1)
                order_m = np.argsort(mid_d)
                i2 = int(sm[order_m[0]]) if int(sm[order_m[0]]) != i1 else int(sm[order_m[1]])
            else:
                i2 = (i1 + 1) % P
            idx1.append(i1)
            idx2.append(i2)
            init_counts.append(max(float(len(sm)), 1.0))

    i1_t = torch.tensor(idx1, dtype=torch.long)
    i2_t = torch.tensor(idx2, dtype=torch.long)
    X1, X2 = X[:, i1_t, :], X[:, i2_t, :]

    # Jointly optimize mixing logits alpha [24] and mass logits [42] via Adam + L-BFGS
    alpha = torch.zeros(24, dtype=torch.float64, requires_grad=True)
    m_init = torch.zeros(42, dtype=torch.float64)
    c_arr = np.array(init_counts, dtype=np.float64)
    m_init[:24] = torch.from_numpy(np.log(c_arr / c_arr.sum()))
    p_arr = c_arr[0::2] + c_arr[1::2]
    m_init[24:36] = torch.from_numpy(np.log(p_arr / p_arr.sum()))
    q_arr = p_arr[0::2] + p_arr[1::2]
    m_init[36:42] = torch.from_numpy(np.log(q_arr / q_arr.sum()))
    for sl in (slice(0, 24), slice(24, 36), slice(36, 42)):
        m_init[sl] -= m_init[sl].mean()
    masses = m_init.clone().requires_grad_(True)

    _, target_16 = _moment_matrix_and_target(X, 0.5 * (X1 + X2))

    def eval_loss(a_param, m_param, cons_weight):
        w = torch.sigmoid(a_param)
        V_fine = w[None, :, None] * X1 + (1.0 - w)[None, :, None] * X2
        V_pair = 0.5 * (V_fine[:, 0::2, :] + V_fine[:, 1::2, :])
        V_quad = 0.25 * (V_fine[:, 0::4, :] + V_fine[:, 1::4, :] + V_fine[:, 2::4, :] + V_fine[:, 3::4, :])
        V_emit = _reader.peak_hold(torch.cat([V_fine, V_pair, V_quad], dim=1))
        bf = torch.softmax(m_param[:24], dim=0)
        bp = torch.softmax(m_param[24:36], dim=0)
        bq = torch.softmax(m_param[36:42], dim=0)
        prior = torch.cat([gates[:, 0:1] * bf[None], gates[:, 1:2] * bp[None], gates[:, 2:3] * bq[None]], dim=1)
        zc, yc, jc = [], [], []
        for p in range(4):
            z, y, j = _tta.response(V_emit[p:p+1], questions, prior)
            zc.append(z); yc.append(y); jc.append(j)
        dz = torch.stack(zc) - zd
        dy = torch.stack(yc) - yd
        dj = torch.stack(jc) - jd
        denh = dy[1:4, :, [3, 6, 7]] - dy[0:1, :, [3, 6, 7]]
        loss_q = (
            dz.square().mean() / (0.00578 ** 2)
            + dy[:, :, :3].square().mean() / (0.00744 ** 2)
            + dy[:, :, 3:8].square().mean() / (0.00484 ** 2)
            + dj.square().mean() / (0.00770 ** 2)
            + denh.square().mean() / (0.00228 ** 2)
        )
        M_mat, _ = _moment_matrix_and_target(X, V_fine)
        cons_res = M_mat @ bf - target_16
        reg = 1e-6 * (a_param.square().mean() + m_param.square().mean())
        return loss_q + cons_weight * cons_res.square().sum() + reg

    opt = torch.optim.Adam([alpha, masses], lr=0.06)
    for step in range(160):
        opt.zero_grad()
        cw = 2e4 if step < 80 else 2e5
        loss = eval_loss(alpha, masses, cw)
        loss.backward()
        opt.step()

    opt_lb = torch.optim.LBFGS([alpha, masses], lr=0.8, max_iter=45, line_search_fn="strong_wolfe")
    def closure():
        opt_lb.zero_grad()
        loss = eval_loss(alpha, masses, 5e5)
        loss.backward()
        return loss
    opt_lb.step(closure)

    # Exact damped-Newton dual KL projection on m_fine for all 16 conservation equalities
    with torch.no_grad():
        a_clamped = alpha.detach().clamp(-14.0, 14.0)
        w = torch.sigmoid(a_clamped)
        V_fine = w[None, :, None] * X1 + (1.0 - w)[None, :, None] * X2
        m_fine_proj = _project_16_conservation(X, V_fine, masses[:24].detach())

    # Re-optimize pair and quartet masses holding V_fine and conserved m_fine fixed
    m_pq = masses[24:].detach().clone().requires_grad_(True)
    opt_pq = torch.optim.LBFGS([m_pq], lr=0.8, max_iter=35, line_search_fn="strong_wolfe")
    V_pair_f = 0.5 * (V_fine[:, 0::2, :] + V_fine[:, 1::2, :])
    V_quad_f = 0.25 * (V_fine[:, 0::4, :] + V_fine[:, 1::4, :] + V_fine[:, 2::4, :] + V_fine[:, 3::4, :])
    V_emit_f = _reader.peak_hold(torch.cat([V_fine, V_pair_f, V_quad_f], dim=1))
    bf_f = torch.softmax(m_fine_proj, dim=0)

    def closure_pq():
        opt_pq.zero_grad()
        bp = torch.softmax(m_pq[:12], dim=0)
        bq = torch.softmax(m_pq[12:], dim=0)
        prior = torch.cat([gates[:, 0:1] * bf_f[None], gates[:, 1:2] * bp[None], gates[:, 2:3] * bq[None]], dim=1)
        zc, yc, jc = [], [], []
        for p in range(4):
            z, y, j = _tta.response(V_emit_f[p:p+1], questions, prior)
            zc.append(z); yc.append(y); jc.append(j)
        dz = torch.stack(zc) - zd
        dy = torch.stack(yc) - yd
        dj = torch.stack(jc) - jd
        denh = dy[1:4, :, [3, 6, 7]] - dy[0:1, :, [3, 6, 7]]
        loss = (
            dz.square().mean() / (0.00578 ** 2)
            + dy[:, :, :3].square().mean() / (0.00744 ** 2)
            + dy[:, :, 3:8].square().mean() / (0.00484 ** 2)
            + dj.square().mean() / (0.00770 ** 2)
            + denh.square().mean() / (0.00228 ** 2)
            + 1e-6 * m_pq.square().mean()
        )
        loss.backward()
        return loss
    opt_pq.step(closure_pq)

    with torch.no_grad():
        field = torch.full((slots, 4 * P), -60.0, dtype=torch.float64)
        for r in range(slots):
            s1 = 0.5 * a_clamped[r].item() + 10.0
            s2 = -0.5 * a_clamped[r].item() + 10.0
            v1 = max(-60.0, min(60.0, s1 - math.log(4.0)))
            v2 = max(-60.0, min(60.0, s2 - math.log(4.0)))
            i1, i2 = idx1[r], idx2[r]
            for p in range(4):
                field[r, p * P + i1] = v1
                field[r, p * P + i2] = v2
        m_out = torch.cat([m_fine_proj, m_pq.detach()], dim=0)
        for sl in (slice(0, 24), slice(24, 36), slice(36, 42)):
            m_out[sl] = (m_out[sl] - m_out[sl].mean()).clamp(-20.0, 20.0)
    return (field.contiguous(), m_out.contiguous())
'''


def build_extension_file(orig_path: Path, body: str) -> bytes:
    raw = orig_path.read_bytes()
    idx = raw.find(MARKER)
    assert idx >= 0
    prefix = raw[: idx + len(MARKER)]
    return prefix + body.encode("utf-8")


def run_control(name: str, codec_files: dict):
    cdir = CTRL_ROOT / name
    if cdir.exists():
        shutil.rmtree(cdir)
    cdir.mkdir(parents=True, exist_ok=True)
    log_dir = cdir / "logs"
    log_dir.mkdir(exist_ok=True)
    ws_codec = cdir / "codec"
    shutil.copytree(ENV_DIR / "codec", ws_codec)
    for fname, content in codec_files.items():
        (ws_codec / fname).write_bytes(content)

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{ws_codec}:/workspace/codec",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=620)
    dt = time.perf_counter() - t0
    reward_text = (log_dir / "reward.txt").read_text().strip() if (log_dir / "reward.txt").exists() else "MISSING"
    results = json.loads((log_dir / "results.json").read_text()) if (log_dir / "results.json").exists() else {}
    counts = results.get("counts", {})
    fams = results.get("families", {})
    sm = results.get("summary_metrics", {})
    print(f"[{name}] rc={proc.returncode} reward={reward_text} pass={counts.get('pass')}/{counts.get('total')} time={dt:.1f}s")
    for fk, fv in fams.items():
        if fv.get("fail", 0) > 0:
            print(f"    FAIL family {fk}: {fv['pass']}/{fv['total']}")
    if sm.get("pooled"):
        for mk, lim in sm["limits"].items():
            pv = sm["pooled"][mk]
            wv = sm["worst"][mk]
            print(f"    {mk:20s}: pooled={pv:.5f}/{lim['pooled']:.5f} | worst={wv:.5f}/{lim['worst']:.5f}")
    return {
        "name": name,
        "returncode": proc.returncode,
        "reward": float(reward_text) if reward_text != "MISSING" else -1.0,
        "elapsed_sec": round(dt, 2),
        "counts": counts,
        "families": fams,
        "summary_metrics": sm,
        "stdout_tail": proc.stdout[-1200:],
        "stderr_tail": proc.stderr[-800:],
    }


def main():
    CTRL_ROOT.mkdir(parents=True, exist_ok=True)
    svr_orig = ENV_DIR / "codec" / "svr.py"
    tta_orig = ENV_DIR / "codec" / "tta.py"

    controls = [
        ("ctrl1_nop", {}),
        ("ctrl2_standalone_bypass", {
            "svr.py": build_extension_file(svr_orig, CTRL2_BYPASS_SVR_CODE),
            "tta.py": build_extension_file(tta_orig, EXACT_RESPONSE_CODE),
        }),
        ("ctrl3_decoupled_kmeans_static", {
            "svr.py": build_extension_file(svr_orig, CTRL3_DECOUPLED_SVR_CODE),
            "tta.py": build_extension_file(tta_orig, EXACT_RESPONSE_CODE),
        }),
        ("ctrl4_r1_winner", {
            fname: (R1_WINNER_CODEC / fname).read_bytes()
            for fname in ["svr.py", "tta.py", "_calibration.py"]
        }),
        ("ctrl5_strong_competent_r2", {
            "svr.py": build_extension_file(svr_orig, CTRL5_STRONG_COMPETENT_R2_SVR_CODE),
            "tta.py": build_extension_file(tta_orig, EXACT_RESPONSE_CODE),
        }),
    ]

    summary = []
    for name, files in controls:
        summary.append(run_control(name, files))

    out_path = CTRL_ROOT / "r2_controls_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved summary to {out_path}")


if __name__ == "__main__":
    main()
