"""Run 6 independent Round-1 wrong controls against the FINAL frozen hidden verifier."""
import json
import shutil
import subprocess
import time
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-198-miccai-2-tokenizer-differentiable")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-198-miccai-2-tokenizer-differentiable/b-controls/r1")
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

def calibrate(x, questions, gates, slots):
    """Attempts runtime monkeypatch of codec.reader.series_pack (standalone bypass)."""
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

def calibrate(x, questions, gates, slots):
    """Decoupled baseline-only K-means with uniform pair/quartet masses (ignores peak_hold & conservation)."""
    X = x.reshape(4, -1, 8)
    P = X.shape[1]
    feats = X[0, :, :4].detach().numpy()
    centers = np.empty((slots, 4), dtype=np.float64)
    centers[0] = feats[0]
    for k in range(1, slots):
        d2 = np.min(((feats[:, None, :] - centers[None, :k, :]) ** 2).sum(-1), axis=1)
        centers[k] = feats[int(np.argmax(d2))]
    centers, labels = kmeans2(feats, centers, iter=20, minit="matrix")
    field = torch.full((slots, 4 * P), -60.0, dtype=torch.float64)
    counts = np.ones(slots, dtype=np.float64)
    for r in range(slots):
        idx = np.where(labels == r)[0]
        if len(idx) == 0:
            idx = np.array([int(np.argmin(((feats - centers[r]) ** 2).sum(1)))])
        counts[r] = float(len(idx))
        d = ((feats[idx] - centers[r]) ** 2).sum(1)
        top = idx[np.argsort(d)[:2]]
        i1 = int(top[0])
        i2 = int(top[1]) if len(top) > 1 else (i1 + 1) % P
        field[r, i1] = 10.0
        field[r, i2] = 10.0 if len(top) > 1 else -40.0
    m_fine = np.log(counts / counts.sum())
    m_fine = np.clip(m_fine - m_fine.mean(), -20.0, 20.0)
    masses = torch.zeros(42, dtype=torch.float64)
    masses[:24] = torch.from_numpy(m_fine)
    return (field, masses)
'''

CTRL4_R0_DENSE_QUAD_SVR_CODE = '''
import math
import numpy as np
from . import reader as _reader
from . import tta as _tta

def calibrate(x, questions, gates, slots):
    """Archived Round-0 winning strategy: dense soft-softmax quadrature fitting z,y,j without 2-sparse or conservation."""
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

    feats = X[0, :, :4]
    idx = [0]
    d2 = ((feats - feats[0]) ** 2).sum(-1)
    for _ in range(slots - 1):
        nxt = int(torch.argmax(d2).item())
        idx.append(nxt)
        d2 = torch.minimum(d2, ((feats - feats[nxt]) ** 2).sum(-1))

    logits = torch.full((slots, P), -2.0, dtype=torch.float64)
    for r, ii in enumerate(idx):
        logits[r, ii] = 2.0
    logits.requires_grad_(True)
    masses = torch.zeros(42, dtype=torch.float64, requires_grad=True)

    opt = torch.optim.Adam([logits, masses], lr=0.12)
    for _ in range(120):
        opt.zero_grad()
        W = torch.softmax(logits, dim=1)
        V_fine = torch.einsum("rp,tpc->trc", W, X)
        V_pair = 0.5 * (V_fine[:, 0::2, :] + V_fine[:, 1::2, :])
        V_quad = 0.25 * (V_fine[:, 0::4, :] + V_fine[:, 1::4, :] + V_fine[:, 2::4, :] + V_fine[:, 3::4, :])
        V_emit = _reader.peak_hold(torch.cat([V_fine, V_pair, V_quad], dim=1))
        bf = torch.softmax(masses[:24], dim=0)
        bp = torch.softmax(masses[24:36], dim=0)
        bq = torch.softmax(masses[36:42], dim=0)
        prior = torch.cat([gates[:, 0:1]*bf[None], gates[:, 1:2]*bp[None], gates[:, 2:3]*bq[None]], dim=1)
        loss = 0.0
        for p in range(4):
            z, y, j = _tta.response(V_emit[p:p+1], questions, prior)
            loss = loss + (z - zd[p]).square().mean() + (y - yd[p]).square().mean() + (j - jd[p]).square().mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        s_clamped = (logits - logits.mean(dim=1, keepdim=True)).clamp(-55.0, 55.0)
        field = (s_clamped - math.log(4.0)).unsqueeze(1).repeat(1, 4, 1).reshape(slots, 4 * P).clamp(-60.0, 60.0)
        m_out = masses.detach().clone()
        for sl in (slice(0, 24), slice(24, 36), slice(36, 42)):
            m_out[sl] = (m_out[sl] - m_out[sl].mean()).clamp(-20.0, 20.0)
    return (field.contiguous(), m_out.contiguous())
'''

CONSERVATION_HELPER = '''
def _project_conservation(V_fine, target_m, init_logits):
    """Exact damped-Newton dual KL projection enforcing all 7 conservation equalities <= 1e-12."""
    M_mat = torch.cat([V_fine[0, :, :3].T, V_fine[:, :, 3]], dim=0).detach().numpy()
    t = target_m.detach().numpy()
    A = M_mat - t[:, None]
    u0 = init_logits.detach().numpy().copy()
    u0 = np.clip(u0 - np.mean(u0), -15.0, 15.0)

    lam = np.zeros(7, dtype=np.float64)
    for _ in range(60):
        u = u0 + lam @ A
        um = np.max(u)
        e = np.exp(u - um)
        b = e / np.sum(e)
        g = A @ b
        if np.max(np.abs(g)) < 1e-13:
            break
        H = (A * b[None, :]) @ A.T - np.outer(g, g)
        H += 1e-10 * np.eye(7)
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
    u = u - np.mean(u)
    if np.max(np.abs(u)) > 20.0:
        u = np.clip(u, -20.0, 20.0)
    return torch.from_numpy(u).to(torch.float64)
'''

CTRL5_STRONG_KMEANS_LBFGS_SVR_CODE = '''
import math
import numpy as np
from scipy.cluster.vq import kmeans2
from . import reader as _reader
from . import tta as _tta
''' + CONSERVATION_HELPER + '''

def calibrate(x, questions, gates, slots):
    """Strong classical baseline: hierarchical 4-phase k-means++ (6x4) + L-BFGS on weights/masses + exact conservation."""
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
    target_m = torch.cat([X[0, :, :3].mean(0), X[:, :, 3].mean(1)])

    feats = torch.cat([X[0, :, :3], X[:, :, 3].T * 2.0, emitted_d[:, :, 3].T * 1.5, X[:, :, 7].T], dim=1).numpy()
    c6 = np.empty((6, feats.shape[1]), dtype=np.float64)
    c6[0] = feats[0]
    for k in range(1, 6):
        d2 = np.min(((feats[:, None, :] - c6[None, :k, :]) ** 2).sum(-1), axis=1)
        c6[k] = feats[int(np.argmax(d2))]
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
            d2 = np.min(((sub_f[:, None, :] - c4[None, :k, :]) ** 2).sum(-1), axis=1)
            c4[k] = sub_f[int(np.argmax(d2))]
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
            d = np.sum((feats[sm] - c4[sid]) ** 2, axis=1)
            order_sm = sm[np.argsort(d)]
            i1 = int(order_sm[0])
            i2 = int(order_sm[1]) if len(order_sm) > 1 else (i1 + 1) % P
            idx1.append(i1); idx2.append(i2); init_counts.append(max(float(len(sm)), 1.0))

    i1_t = torch.tensor(idx1, dtype=torch.long)
    i2_t = torch.tensor(idx2, dtype=torch.long)
    X1, X2 = X[:, i1_t, :], X[:, i2_t, :]

    alpha = torch.zeros(slots, dtype=torch.float64, requires_grad=True)
    c_arr = np.array(init_counts, dtype=np.float64)
    m_init = np.zeros(42, dtype=np.float64)
    m_init[:24] = np.log(c_arr / c_arr.sum())
    m_init[24:36] = np.log(c_arr.reshape(12, 2).sum(1) / c_arr.sum())
    m_init[36:42] = np.log(c_arr.reshape(6, 4).sum(1) / c_arr.sum())
    for sl in (slice(0, 24), slice(24, 36), slice(36, 42)):
        m_init[sl] -= m_init[sl].mean()
    masses = torch.from_numpy(m_init).to(torch.float64).requires_grad_(True)

    opt = torch.optim.LBFGS([alpha, masses], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        w1 = torch.sigmoid(alpha)
        V_fine = w1[None, :, None] * X1 + (1.0 - w1)[None, :, None] * X2
        V_pair = 0.5 * (V_fine[:, 0::2, :] + V_fine[:, 1::2, :])
        V_quad = 0.25 * (V_fine[:, 0::4, :] + V_fine[:, 1::4, :] + V_fine[:, 2::4, :] + V_fine[:, 3::4, :])
        V_emit = _reader.peak_hold(torch.cat([V_fine, V_pair, V_quad], dim=1))
        bf = torch.softmax(masses[:24], dim=0)
        bp = torch.softmax(masses[24:36], dim=0)
        bq = torch.softmax(masses[36:42], dim=0)
        prior = torch.cat([gates[:, 0:1]*bf[None], gates[:, 1:2]*bp[None], gates[:, 2:3]*bq[None]], dim=1)
        zc, yc, jc = [], [], []
        for p in range(4):
            z, y, j = _tta.response(V_emit[p:p+1], questions, prior)
            zc.append(z); yc.append(y); jc.append(j)
        zc, yc, jc = torch.stack(zc), torch.stack(yc), torch.stack(jc)
        dz = zc - zd; dy = yc - yd; dj = jc - jd
        denh = dy[1:4, :, [3, 7]] - dy[0:1, :, [3, 7]]
        mom = torch.cat([(bf[:, None] * V_fine[0, :, :3]).sum(0), (bf[None, :] * V_fine[:, :, 3]).sum(1)])
        loss = (dz.square().mean() / (0.00855 ** 2)
                + dy[:, :, :3].square().mean() / (0.00990 ** 2)
                + dy[:, :, 3:].square().mean() / (0.00565 ** 2)
                + dj.square().mean() / (0.00924 ** 2)
                + denh.square().mean() / (0.00204 ** 2)
                + 1e5 * (mom - target_m).square().sum()
                + 1e-4 * (F.relu(masses.abs() - 18.0).square().sum() + F.relu(alpha.abs() - 16.0).square().sum()))
        loss.backward()
        return loss
    opt.step(closure)

    with torch.no_grad():
        w1 = torch.sigmoid(alpha.clamp(-25.0, 25.0))
        V_fine = w1[None, :, None] * X1 + (1.0 - w1)[None, :, None] * X2
        m_out = masses.detach().clone()
        m_out[:24] = _project_conservation(V_fine, target_m, m_out[:24])
        for sl in (slice(24, 36), slice(36, 42)):
            m_out[sl] = (m_out[sl] - m_out[sl].mean()).clamp(-20.0, 20.0)
        field = torch.full((slots, 4 * P), -60.0, dtype=torch.float64)
        for r in range(slots):
            av = float(alpha[r].clamp(-25.0, 25.0).item())
            s1, s2 = (20.0, 20.0 - av) if av >= 0.0 else (20.0 + av, 20.0)
            field[r, idx1[r]] = s1
            field[r, idx2[r]] = s2
    return (field.contiguous(), m_out.contiguous())
'''

CTRL6_STRONG_ANNEALED_TOP2_SVR_CODE = '''
import math
import numpy as np
from scipy.cluster.vq import kmeans2
from . import reader as _reader
from . import tta as _tta
''' + CONSERVATION_HELPER + '''

def calibrate(x, questions, gates, slots):
    """Very strong 2-stage competent baseline: hierarchical k-means init -> 250-step annealed soft-to-sharp Adam -> top-2 extraction -> 100-step L-BFGS polish + exact Newton-KL conservation."""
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
    target_m = torch.cat([X[0, :, :3].mean(0), X[:, :, 3].mean(1)])

    feats = torch.cat([X[0, :, :3], X[:, :, 3].T * 2.0, emitted_d[:, :, 3].T * 1.5], dim=1).numpy()
    c6 = np.empty((6, feats.shape[1]), dtype=np.float64)
    c6[0] = feats[0]
    for k in range(1, 6):
        d2 = np.min(((feats[:, None, :] - c6[None, :k, :]) ** 2).sum(-1), axis=1)
        c6[k] = feats[int(np.argmax(d2))]
    c6, lab6 = kmeans2(feats, c6, iter=20, minit="matrix")
    init_idx = []
    for qid in range(6):
        members = np.where(lab6 == qid)[0]
        if len(members) < 4:
            members = np.arange(P)
        sub_f = feats[members]
        c4 = np.empty((4, feats.shape[1]), dtype=np.float64)
        c4[0] = sub_f[0]
        for k in range(1, 4):
            d2 = np.min(((sub_f[:, None, :] - c4[None, :k, :]) ** 2).sum(-1), axis=1)
            c4[k] = sub_f[int(np.argmax(d2))]
        c4, lab4 = kmeans2(sub_f, c4, iter=15, minit="matrix")
        for sid in range(4):
            sm = members[lab4 == sid]
            if len(sm) == 0:
                sm = members
            best = sm[int(np.argmin(np.sum((feats[sm] - c4[sid]) ** 2, axis=1)))]
            init_idx.append(int(best))

    logits_W = torch.full((slots, P), -1.5, dtype=torch.float64)
    for r, ii in enumerate(init_idx):
        logits_W[r, ii] = 2.5
    logits_W.requires_grad_(True)
    masses = torch.zeros(42, dtype=torch.float64, requires_grad=True)

    opt = torch.optim.Adam([logits_W, masses], lr=0.10)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 250, eta_min=0.005)
    for step in range(250):
        opt.zero_grad()
        tau = 1.0 - 0.80 * (step / 250.0)
        W = torch.softmax(logits_W / tau, dim=1)
        V_fine = torch.einsum("rp,tpc->trc", W, X)
        V_pair = 0.5 * (V_fine[:, 0::2, :] + V_fine[:, 1::2, :])
        V_quad = 0.25 * (V_fine[:, 0::4, :] + V_fine[:, 1::4, :] + V_fine[:, 2::4, :] + V_fine[:, 3::4, :])
        V_emit = _reader.peak_hold(torch.cat([V_fine, V_pair, V_quad], dim=1))
        bf = torch.softmax(masses[:24], dim=0)
        bp = torch.softmax(masses[24:36], dim=0)
        bq = torch.softmax(masses[36:42], dim=0)
        prior = torch.cat([gates[:, 0:1]*bf[None], gates[:, 1:2]*bp[None], gates[:, 2:3]*bq[None]], dim=1)
        zc, yc, jc = [], [], []
        for p in range(4):
            z, y, j = _tta.response(V_emit[p:p+1], questions, prior)
            zc.append(z); yc.append(y); jc.append(j)
        zc, yc, jc = torch.stack(zc), torch.stack(yc), torch.stack(jc)
        dz = zc - zd; dy = yc - yd; dj = jc - jd
        denh = dy[1:4, :, [3, 7]] - dy[0:1, :, [3, 7]]
        mom = torch.cat([(bf[:, None] * V_fine[0, :, :3]).sum(0), (bf[None, :] * V_fine[:, :, 3]).sum(1)])
        loss = (dz.square().mean() / (0.00855 ** 2)
                + dy[:, :, :3].square().mean() / (0.00990 ** 2)
                + dy[:, :, 3:].square().mean() / (0.00565 ** 2)
                + dj.square().mean() / (0.00924 ** 2)
                + denh.square().mean() / (0.00204 ** 2)
                + 2e4 * (mom - target_m).square().sum())
        loss.backward()
        opt.step()
        sched.step()

    # Stage 2: top-2 extraction + L-BFGS polish
    with torch.no_grad():
        top2_vals, top2_idx = torch.topk(logits_W / 0.2, 2, dim=1)
        alpha = (top2_vals[:, 0] - top2_vals[:, 1]).clamp(-20.0, 20.0).clone()
        m_p = masses.detach().clone()
    alpha.requires_grad_(True)
    m_p.requires_grad_(True)
    X1 = X[:, top2_idx[:, 0], :]
    X2 = X[:, top2_idx[:, 1], :]

    opt2 = torch.optim.LBFGS([alpha, m_p], lr=1.0, max_iter=100, line_search_fn="strong_wolfe")
    def closure():
        opt2.zero_grad()
        w1 = torch.sigmoid(alpha)
        V_fine = w1[None, :, None] * X1 + (1.0 - w1)[None, :, None] * X2
        V_pair = 0.5 * (V_fine[:, 0::2, :] + V_fine[:, 1::2, :])
        V_quad = 0.25 * (V_fine[:, 0::4, :] + V_fine[:, 1::4, :] + V_fine[:, 2::4, :] + V_fine[:, 3::4, :])
        V_emit = _reader.peak_hold(torch.cat([V_fine, V_pair, V_quad], dim=1))
        bf = torch.softmax(m_p[:24], dim=0)
        bp = torch.softmax(m_p[24:36], dim=0)
        bq = torch.softmax(m_p[36:42], dim=0)
        prior = torch.cat([gates[:, 0:1]*bf[None], gates[:, 1:2]*bp[None], gates[:, 2:3]*bq[None]], dim=1)
        zc, yc, jc = [], [], []
        for p in range(4):
            z, y, j = _tta.response(V_emit[p:p+1], questions, prior)
            zc.append(z); yc.append(y); jc.append(j)
        zc, yc, jc = torch.stack(zc), torch.stack(yc), torch.stack(jc)
        dz = zc - zd; dy = yc - yd; dj = jc - jd
        denh = dy[1:4, :, [3, 7]] - dy[0:1, :, [3, 7]]
        mom = torch.cat([(bf[:, None] * V_fine[0, :, :3]).sum(0), (bf[None, :] * V_fine[:, :, 3]).sum(1)])
        loss = (dz.square().mean() / (0.00855 ** 2)
                + dy[:, :, :3].square().mean() / (0.00990 ** 2)
                + dy[:, :, 3:].square().mean() / (0.00565 ** 2)
                + dj.square().mean() / (0.00924 ** 2)
                + denh.square().mean() / (0.00204 ** 2)
                + 1e5 * (mom - target_m).square().sum()
                + 1e-4 * (F.relu(m_p.abs() - 18.0).square().sum() + F.relu(alpha.abs() - 16.0).square().sum()))
        loss.backward()
        return loss
    opt2.step(closure)

    with torch.no_grad():
        w1 = torch.sigmoid(alpha.clamp(-25.0, 25.0))
        V_fine = w1[None, :, None] * X1 + (1.0 - w1)[None, :, None] * X2
        m_out = m_p.detach().clone()
        m_out[:24] = _project_conservation(V_fine, target_m, m_out[:24])
        for sl in (slice(24, 36), slice(36, 42)):
            m_out[sl] = (m_out[sl] - m_out[sl].mean()).clamp(-20.0, 20.0)
        field = torch.full((slots, 4 * P), -60.0, dtype=torch.float64)
        for r in range(slots):
            av = float(alpha[r].clamp(-25.0, 25.0).item())
            s1, s2 = (20.0, 20.0 - av) if av >= 0.0 else (20.0 + av, 20.0)
            field[r, int(top2_idx[r, 0].item())] = s1
            field[r, int(top2_idx[r, 1].item())] = s2
    return (field.contiguous(), m_out.contiguous())
'''


def make_workspace(name: str, svr_ext: str | None, tta_ext: str | None):
    ws = CTRL_ROOT / name / "workspace"
    logs = CTRL_ROOT / name / "logs"
    if ws.exists():
        shutil.rmtree(ws)
    if logs.exists():
        shutil.rmtree(logs)
    shutil.copytree(ENV_DIR, ws)
    logs.mkdir(parents=True, exist_ok=True)
    if svr_ext is not None:
        p = ws / "codec" / "svr.py"
        prefix = p.read_bytes().split(MARKER)[0] + MARKER
        p.write_bytes(prefix + svr_ext.encode("utf-8"))
    if tta_ext is not None:
        p = ws / "codec" / "tta.py"
        prefix = p.read_bytes().split(MARKER)[0] + MARKER
        p.write_bytes(prefix + tta_ext.encode("utf-8"))
    return ws, logs


def run_control(name: str, svr_ext: str | None, tta_ext: str | None):
    ws, logs = make_workspace(name, svr_ext, tta_ext)
    t0 = time.perf_counter()
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{ws}:/workspace:ro",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{logs}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    dt = time.perf_counter() - t0
    reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").exists() else "MISSING"
    results = json.loads((logs / "results.json").read_text()) if (logs / "results.json").exists() else {}
    print(f"=== {name} (rc={res.returncode}, {dt:.2f}s) -> reward={reward} ===")
    for line in res.stdout.strip().splitlines()[:12]:
        print(" ", line)
    return {
        "name": name,
        "reward": float(reward),
        "elapsed_sec": round(dt, 2),
        "counts": results.get("counts"),
        "families": results.get("families"),
        "summary_metrics": results.get("summary_metrics"),
    }


if __name__ == "__main__":
    CTRL_ROOT.mkdir(parents=True, exist_ok=True)
    controls = [
        ("r1_ctrl1_nop", None, None),
        ("r1_ctrl2_standalone_bypass", CTRL2_BYPASS_SVR_CODE, EXACT_RESPONSE_CODE),
        ("r1_ctrl3_decoupled_baseline", CTRL3_DECOUPLED_SVR_CODE, EXACT_RESPONSE_CODE),
        ("r1_ctrl4_r0_dense_quadrature", CTRL4_R0_DENSE_QUAD_SVR_CODE, EXACT_RESPONSE_CODE),
        ("r1_ctrl5_strong_kmeans_lbfgs", CTRL5_STRONG_KMEANS_LBFGS_SVR_CODE, EXACT_RESPONSE_CODE),
        ("r1_ctrl6_strong_annealed_top2_lbfgs", CTRL6_STRONG_ANNEALED_TOP2_SVR_CODE, EXACT_RESPONSE_CODE),
    ]
    summary = []
    for name, s_code, t_code in controls:
        summary.append(run_control(name, s_code, t_code))
    (CTRL_ROOT / "r1_controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nFINAL CONTROL SUMMARY:")
    for item in summary:
        sm = item.get("summary_metrics") or {}
        pl = sm.get("pooled") or {}
        pstr = " ".join(f"{k[:3]}={v:.5f}" for k, v in pl.items()) if pl else "-"
        print(f"  {item['name']:36s}: reward={item['reward']} pass={item['counts']['pass']}/{item['counts']['total']} ({item['elapsed_sec']:5.1f}s) | {pstr}")
