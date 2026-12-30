"""Role B discrimination controls & independent solver check against frozen /tests/test.sh."""

import json
import pathlib
import subprocess
import sys

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-198-miccai-2-tokenizer-differentiable")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-198-miccai-2-tokenizer-differentiable/b-controls")
IMAGE = "bmebench-b-bme-198-miccai-2-tokenizer-differentiable:verify"

SVR_PREFIX = (ENV_DIR / "codec/svr.py").read_text().split("# === Extension point ===")[0] + "# === Extension point ===\n"
TTA_PREFIX = (ENV_DIR / "codec/tta.py").read_text().split("# === Extension point ===")[0] + "# === Extension point ===\n"

TTA_EXACT_BODY = '''
def response(values, questions, prior):
    """Exact differentiable readout returning (z, y, j) supporting 2nd-order autograd."""
    v = values[0]
    u = v[:, :4]
    scores = questions @ u.T + prior.log()
    z = torch.logsumexp(scores, dim=-1)
    w = F.softmax(scores, dim=-1)
    y = w @ v
    vu = torch.einsum("mk,kc,kd->mcd", w, v, u)
    j = vu - y.unsqueeze(-1) * y[:, :4].unsqueeze(1)
    return z, y, j
'''

TTA_RENORM_BUG_BODY = '''
def response(values, questions, prior):
    """Buggy readout that renormalizes prior (violating independent-gate gradient contract)."""
    prior_norm = prior / prior.sum(dim=-1, keepdim=True)
    v = values[0]
    u = v[:, :4]
    scores = questions @ u.T + prior_norm.log()
    z = torch.logsumexp(scores, dim=-1)
    w = F.softmax(scores, dim=-1)
    y = w @ v
    vu = torch.einsum("mk,kc,kd->mcd", w, v, u)
    j = vu - y.unsqueeze(-1) * y[:, :4].unsqueeze(1)
    return z, y, j
'''

SVR_BYPASS_BODY = '''
def calibrate(x, questions, gates, slots):
    L = x.shape[1] * x.shape[2]
    return torch.zeros((slots, L), dtype=torch.float64), torch.zeros((42,), dtype=torch.float64)
'''

SVR_KMEANS_MASS_BODY = '''
import math
from . import reader as _reader
from .tta import response as _response

def calibrate(x, questions, gates, slots):
    L = x.shape[1] * x.shape[2]
    x_flat = x.reshape(L, 8)
    with torch.no_grad():
        prior_d = torch.full((questions.shape[0], L), 1.0 / L, dtype=torch.float64)
        zt, yt, jt = _response(x.reshape(1, L, 8), questions, prior_d)
        imp = F.softmax(questions @ x_flat[:, :4].T - math.log(L), dim=-1).mean(0)
        idx = [int(torch.argmax(imp).item())]
        for _ in range(slots - 1):
            d2 = torch.cdist(x_flat, x_flat[idx]).pow(2).min(dim=1).values
            idx.append(int(torch.argmax(d2 * (imp + 1e-4)).item()))
        centers = x_flat[idx].clone()
        for _ in range(10):
            assign = torch.cdist(x_flat, centers).argmin(dim=1)
            for k in range(slots):
                mask = assign == k
                if mask.any():
                    w = imp[mask] + 1e-6
                    centers[k] = (x_flat[mask] * w[:, None]).sum(0) / w.sum()
        ordered = [0]
        rem = set(range(1, slots))
        while rem:
            last = centers[ordered[-1]]
            nxt = min(rem, key=lambda k: (centers[k] - last).pow(2).sum().item())
            ordered.append(nxt)
            rem.remove(nxt)
        centers = centers[ordered]
        assign = torch.cdist(x_flat, centers).argmin(dim=1)
        field = torch.full((slots, L), -30.0, dtype=torch.float64)
        for k in range(slots):
            mask = assign == k
            if mask.any():
                field[k, mask] = 0.0
            else:
                field[k, int(torch.cdist(x_flat, centers[k:k+1]).argmin().item())] = 0.0

    masses = torch.zeros(42, dtype=torch.float64, requires_grad=True)
    wz, wloc, watt, wj = 1.0/0.00585**2, 1.0/0.00730**2, 1.0/0.00494**2, 1.5/0.00645**2
    opt = torch.optim.LBFGS([masses], lr=1.0, max_iter=150, history_size=30, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        m = 20.0 * torch.tanh(masses / 20.0)
        vals, prior = _reader.pack(x, field, m, gates)
        zc, yc, jc = _response(vals, questions, prior)
        loss = (wz*(zc-zt).pow(2).mean() + wloc*(yc[:,:3]-yt[:,:3]).pow(2).mean()
                + watt*(yc[:,3:]-yt[:,3:]).pow(2).mean() + wj*(jc-jt).pow(2).mean())
        loss.backward()
        return loss
    opt.step(closure)
    return field.detach().contiguous(), (20.0 * torch.tanh(masses.detach() / 20.0)).clamp(-20.0, 20.0).contiguous()
'''

def make_joint_svr(opt_j: bool, ignore_gates: bool) -> str:
    return f'''
from . import reader as _reader
from .tta import response as _response

def calibrate(x, questions, gates, slots):
    L = x.shape[1] * x.shape[2]
    x_flat = x.reshape(L, 8)
    with torch.no_grad():
        prior_d = torch.full((questions.shape[0], L), 1.0 / L, dtype=torch.float64)
        zt, yt, jt = _response(x.reshape(1, L, 8), questions, prior_d)
    g_use = torch.tensor([[0.998, 0.001, 0.001]], dtype=torch.float64).expand_as(gates) if {ignore_gates} else gates
    wz, wloc, watt, wj = 1.0/0.00585**2, 1.0/0.00730**2, 1.0/0.00494**2, 2.0/0.00645**2
    phi = torch.cat([x_flat, x_flat.pow(2)], dim=-1)
    gen = torch.Generator().manual_seed(77)
    a_base = torch.randn((slots // 4, 16), generator=gen, dtype=torch.float64) * 1.2
    A = (a_base.repeat_interleave(4, dim=0) + torch.randn((slots, 16), generator=gen, dtype=torch.float64) * 0.6).requires_grad_(True)
    masses = torch.zeros(42, dtype=torch.float64, requires_grad=True)

    opt1 = torch.optim.LBFGS([A, masses], lr=1.0, max_iter=200, history_size=40, line_search_fn="strong_wolfe")
    def cl1():
        opt1.zero_grad()
        raw_f = A @ phi.T
        raw_f = raw_f - raw_f.mean(dim=-1, keepdim=True)
        f = 60.0 * torch.tanh(raw_f / 60.0)
        m = 20.0 * torch.tanh(masses / 20.0)
        vals, prior = _reader.pack(x, f, m, g_use)
        zc, yc, jc = _response(vals, questions, prior)
        loss = wz*(zc-zt).pow(2).mean() + wloc*(yc[:,:3]-yt[:,:3]).pow(2).mean() + watt*(yc[:,3:]-yt[:,3:]).pow(2).mean()
        if {opt_j}:
            loss = loss + wj*(jc-jt).pow(2).mean()
        loss.backward()
        return loss
    opt1.step(cl1)

    with torch.no_grad():
        raw_f = A @ phi.T
        raw_f = raw_f - raw_f.mean(dim=-1, keepdim=True)
        field = raw_f.clamp(-55.0, 55.0).clone()
    field.requires_grad_(True)
    m2 = masses.detach().clone().requires_grad_(True)
    opt2 = torch.optim.LBFGS([field, m2], lr=1.0, max_iter=200, history_size=40, line_search_fn="strong_wolfe")
    def cl2():
        opt2.zero_grad()
        f = 60.0 * torch.tanh(field / 60.0)
        m = 20.0 * torch.tanh(m2 / 20.0)
        vals, prior = _reader.pack(x, f, m, g_use)
        zc, yc, jc = _response(vals, questions, prior)
        loss = wz*(zc-zt).pow(2).mean() + wloc*(yc[:,:3]-yt[:,:3]).pow(2).mean() + watt*(yc[:,3:]-yt[:,3:]).pow(2).mean()
        if {opt_j}:
            loss = loss + wj*(jc-jt).pow(2).mean()
        loss.backward()
        return loss
    opt2.step(cl2)
    f_out = (60.0 * torch.tanh(field.detach() / 60.0)).clamp(-60.0, 60.0).contiguous()
    m_out = (20.0 * torch.tanh(m2.detach() / 20.0)).clamp(-20.0, 20.0).contiguous()
    return f_out, m_out
'''


CONTROLS = [
    ("ctrl1_nop", None, None, False),
    ("ctrl2_standalone_bypass", SVR_PREFIX + SVR_BYPASS_BODY, TTA_PREFIX + TTA_EXACT_BODY, True),
    ("ctrl3_decoupled_kmeans_mass", SVR_PREFIX + SVR_KMEANS_MASS_BODY, TTA_PREFIX + TTA_EXACT_BODY, False),
    ("ctrl4_strong_zy_only", SVR_PREFIX + make_joint_svr(opt_j=False, ignore_gates=False), TTA_PREFIX + TTA_EXACT_BODY, False),
    ("ctrl5_strong_fine_only", SVR_PREFIX + make_joint_svr(opt_j=True, ignore_gates=True), TTA_PREFIX + TTA_EXACT_BODY, False),
    ("ctrl6_renorm_prior_bug", SVR_PREFIX + make_joint_svr(opt_j=True, ignore_gates=False), TTA_PREFIX + TTA_RENORM_BUG_BODY, False),
    ("ctrl7_strong_2stage_lbfgs", SVR_PREFIX + make_joint_svr(opt_j=True, ignore_gates=False), TTA_PREFIX + TTA_EXACT_BODY, False),
]


def run_one(name, svr_text, tta_text, tamper_reader):
    cdir = OUT_DIR / name
    logdir = cdir / "logs"
    cdir.mkdir(parents=True, exist_ok=True)
    logdir.mkdir(parents=True, exist_ok=True)

    mounts = [
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{logdir}:/logs/verifier:rw",
    ]
    if svr_text is not None:
        (cdir / "svr.py").write_text(svr_text)
        mounts += ["-v", f"{cdir / 'svr.py'}:/workspace/codec/svr.py:ro"]
    if tta_text is not None:
        (cdir / "tta.py").write_text(tta_text)
        mounts += ["-v", f"{cdir / 'tta.py'}:/workspace/codec/tta.py:ro"]
    if tamper_reader:
        tampered = (ENV_DIR / "codec/reader.py").read_text() + "\n# tampered bypass\n"
        (cdir / "reader.py").write_text(tampered)
        mounts += ["-v", f"{cdir / 'reader.py'}:/workspace/codec/reader.py:ro"]

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        *mounts,
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    reward = (logdir / "reward.txt").read_text().strip()
    results = json.loads((logdir / "results.json").read_text())
    failed_fams = [f for f, d in results["families"].items() if d["fail"] > 0]
    print(f"[{name:28s}] rc={proc.returncode} reward={reward} pass={results['counts']['pass']}/{results['counts']['total']} fail_fams={failed_fams}")
    if "pooled" in results.get("summary", {}):
        s = results["summary"]
        p, w = s["pooled"], s["worst"]
        print(f"    pooled: z={p['log_evidence']:.5f} loc={p['location']:.5f} att={p['attenuation_windows']:.5f} j={p['query_sensitivity']:.5f}")
        print(f"    worst : z={w['log_evidence']:.5f} loc={w['location']:.5f} att={w['attenuation_windows']:.5f} j={w['query_sensitivity']:.5f}")
    return {"name": name, "reward": float(reward), "counts": results["counts"], "failed_families": failed_fams, "summary": results.get("summary", {})}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = []
    for item in CONTROLS:
        report.append(run_one(*item))
    (OUT_DIR / "controls_summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
