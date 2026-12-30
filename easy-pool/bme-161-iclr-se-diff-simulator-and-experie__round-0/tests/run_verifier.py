"""Blind independent hidden verifier for the paced twelve-lead ECG calibration task."""
import hashlib
import json
import multiprocessing as mp
import os
import resource
import sys
import time
import traceback
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import numpy as np
import torch

torch.set_num_threads(1)

from engine import instrument, probe
from utils import plant
import workloads

# Exact digests from PUBLIC-HANDOFF.md for immutable workspace files.
IMMUTABLE_SHA256 = {
    "engine.py": "4ec19ea46519488eea02571694ae6ad6c6f9bf9d0896016004191d550d090d09",
    "utils/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "utils/frontal.py": "35e5dae6207efb1a2aa533757262b8e15b4a3e41aed8475d1db1f5ae684c5857",
    "utils/plant.py": "e14e7da304615b40648d3bbb73001daaaedb0068758cdd02c0760e8c2426a747",
    "vae/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "vae/vae_model.py": "b5352e76c6e7b005ec9286a45f8334154fbbf399198a0627cb72b725da4d4424",
}

METRIC_KEYS = [
    "voltage_uV",
    "slew_mV_s",
    "atrial_uV",
    "late_uV",
    "spectral",
    "guidance_pct",
]

POOLED_LIMITS = {
    "voltage_uV": 7.2,
    "slew_mV_s": 0.247,
    "atrial_uV": 6.6,
    "late_uV": 7.35,
    "spectral": 0.0545,
    "guidance_pct": 1.8,
}

REGIME_LIMITS = {
    "voltage_uV": 8.7,
    "slew_mV_s": 0.294,
    "atrial_uV": 8.0,
    "late_uV": 9.18,
    "spectral": 0.0648,
    "guidance_pct": 2.06,
}

MAX_MEMORY_MIB = 3072.0  # 3 GiB


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _ref_beat_losses(h: torch.Tensor, eta, u: np.ndarray, phase: np.ndarray) -> torch.Tensor:
    src = torch.as_tensor(plant.drive(eta, u, phase), dtype=torch.float64, device=h.device)
    F = src - h[:, :, :-1]
    D = float(plant.FS) * (h[:, :, 1:] - h[:, :, :-1])
    l1 = (D - F).square().mean()

    FI, FII, FIII = F[:, 0], F[:, 1], F[:, 2]
    r1 = D[:, 0] - (FII - FIII)
    r2 = D[:, 1] - (FI + FIII)
    r3 = D[:, 2] - (FII - FI)
    r4 = D[:, 3] - (-0.5 * (FI + FII))
    r5 = D[:, 4] - (0.5 * (FI - FIII))
    r6 = D[:, 5] - (0.5 * (FII + FIII))
    l2 = torch.stack([r1, r2, r3, r4, r5, r6], dim=1).square().mean()

    sim = torch.as_tensor(plant.render(eta, u, phase), dtype=torch.float64, device=h.device)

    def _spec_log(x: torch.Tensor) -> torch.Tensor:
        xm = x - x.mean(dim=-1, keepdim=True)
        ft = torch.fft.rfft(xm, n=300, dim=-1)[..., 1:25]
        return torch.log(0.05 + ft.abs())

    sh = _spec_log(h)
    ss = _spec_log(sim)
    l3 = (sh[:, None, :, :] - ss[None, :, :, :]).square().mean()
    return torch.stack([l1, l2, l3])


def _ref_loss_and_grads(sched, decoder, xt, noise_estim, t_idx, eta, u, phase):
    ne = noise_estim.detach().clone().requires_grad_(True)
    alphas = sched.alphas_cumprod.to(xt.device)
    alpha_t = alphas[t_idx].view(-1, 1, 1)
    x0 = (xt - (1.0 - alpha_t).sqrt() * ne) / alpha_t.sqrt()
    h = decoder(x0).permute(0, 2, 1)
    losses = _ref_beat_losses(h, eta, u, phase)
    grads = []
    for k in range(3):
        g = torch.autograd.grad(losses[k], ne, retain_graph=(k < 2))[0].detach().numpy()
        grads.append(g)
    return losses.detach().numpy(), grads


def _check_eta_admissibility(eta, u_q, phase_q):
    if not isinstance(eta, (tuple, list)) or len(eta) != 5:
        return False, "fit must return a 5-tuple (c, d, w, A, B)", None
    expected_shapes = [(5,), (5,), (5,), (8, 5), (8, 5)]
    arrs = []
    for idx, (arr, shp) in enumerate(zip(eta, expected_shapes)):
        if not isinstance(arr, np.ndarray):
            return False, f"eta[{idx}] is not a numpy.ndarray", None
        if arr.dtype != np.float64:
            return False, f"eta[{idx}] dtype is {arr.dtype}, expected float64", None
        if arr.shape != shp:
            return False, f"eta[{idx}] shape is {arr.shape}, expected {shp}", None
        if not np.all(np.isfinite(arr)):
            return False, f"eta[{idx}] contains non-finite values", None
        arrs.append(arr)
    c, d, w, A, B = arrs
    if not (np.all(w >= 0.035) and np.all(w <= 0.50)):
        return False, f"width out of [0.035, 0.50]: min={w.min():.6f}, max={w.max():.6f}", None
    if not np.all(np.abs(c) + np.abs(d) <= 2.95):
        return False, f"|c|+|d| exceeded 2.95: max={float(np.max(np.abs(c)+np.abs(d))):.6f}", None
    if not np.all(np.abs(A) + np.abs(B) <= 6000.0):
        return False, f"|A|+|B| exceeded 6000: max={float(np.max(np.abs(A)+np.abs(B))):.4f}", None
    gaps = (c[1:] - c[:-1]) - np.abs(d[1:] - d[:-1])
    if not np.all(gaps >= 0.04):
        return False, f"adjacent center gap < 0.04 rad: min_gap={float(gaps.min()):.6f}", None
    H = plant.render(tuple(arrs), u_q, phase_q)
    if not np.all(np.isfinite(H)):
        return False, "rendered clean query voltage has non-finite values", None
    mx_v = float(np.max(np.abs(H)))
    if mx_v > 5.0:
        return False, f"rendered query voltage exceeded 5.0 mV: max={mx_v:.6f}", None
    return True, "ok", H


def _within_tol(val: np.ndarray, ref: np.ndarray) -> bool:
    if not np.all(np.isfinite(val)):
        return False
    return bool(np.all(np.abs(val - ref) <= 2e-8 + 2e-7 * np.abs(ref)))


def _spec_np(x: np.ndarray) -> np.ndarray:
    xm = x - x.mean(axis=-1, keepdims=True)
    return np.log(0.05 + np.abs(np.fft.rfft(xm, n=300, axis=-1)[..., 1:25]))


def _snapshot_data(data):
    return {
        k: (v.copy() if isinstance(v, np.ndarray) else v)
        for k, v in data.items()
    }


def _data_unchanged(data, snap) -> bool:
    if set(data.keys()) != set(snap.keys()):
        return False
    for k, v in snap.items():
        cur = data[k]
        if isinstance(v, np.ndarray):
            if not isinstance(cur, np.ndarray) or cur.shape != v.shape or cur.dtype != v.dtype:
                return False
            if not np.array_equal(cur, v, equal_nan=True):
                return False
        else:
            if cur != v:
                return False
    return True


def _worker_eval_chunk(task_items):
    """Evaluate a list of (regime_idx, subject_idx) items in an isolated 1-thread worker."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))
    if str(TESTS_DIR) not in sys.path:
        sys.path.insert(0, str(TESTS_DIR))

    from utils.calibration import fit as cand_fit
    from utils.simulator_trainer import get_simulator_loss as cand_get_loss

    decoder, sched = instrument()
    results = []

    for regime_idx, subject_idx in task_items:
        subj = workloads.generate_subject(regime_idx, subject_idx)
        data = subj["data"]
        eta_true = subj["eta_true"]
        u_q = subj["u_q"]
        phase_q = subj["phase_q"]
        T_q = subj["T_q"]
        probe_seed = subj["probe_seed"]

        rec = {
            "regime_idx": regime_idx,
            "subject_idx": subject_idx,
            "phys_ok": False,
            "phys_msg": "",
            "train_ok": False,
            "train_msg": "",
            "readonly_ok": True,
            "metrics": None,
            "error": None,
        }
        try:
            snap_data = _snapshot_data(data)
            eta_fit = cand_fit(data)
            if not _data_unchanged(data, snap_data):
                rec["readonly_ok"] = False

            phys_ok, phys_msg, H = _check_eta_admissibility(eta_fit, u_q, phase_q)
            rec["phys_ok"] = phys_ok
            rec["phys_msg"] = phys_msg
            if not phys_ok:
                results.append(rec)
                continue

            # Probe candidate get_simulator_loss with read-only verification
            xt, ne, t_idx = probe(probe_seed)
            xt_snap = xt.clone()
            ne_snap = ne.detach().clone()
            t_snap = t_idx.clone()
            u_q_snap = u_q.copy()
            ph_q_snap = phase_q.copy()

            loss_cand = cand_get_loss(sched, decoder, xt, ne, t_idx, eta_fit, u_q, phase_q)
            if (
                not torch.equal(xt, xt_snap)
                or not torch.equal(ne.detach(), ne_snap)
                or not torch.equal(t_idx, t_snap)
                or not np.array_equal(u_q, u_q_snap)
                or not np.array_equal(phase_q, ph_q_snap)
            ):
                rec["readonly_ok"] = False

            if (
                not isinstance(loss_cand, torch.Tensor)
                or loss_cand.device.type != "cpu"
                or loss_cand.dtype != torch.float64
                or tuple(loss_cand.shape) != (3,)
            ):
                rec["train_msg"] = (
                    f"bad loss return: type={type(loss_cand)}, "
                    f"dtype={getattr(loss_cand, 'dtype', None)}, "
                    f"shape={getattr(loss_cand, 'shape', None)}, "
                    f"device={getattr(loss_cand, 'device', None)}"
                )
                results.append(rec)
                continue

            cand_vals = loss_cand.detach().numpy()
            if not np.all(np.isfinite(cand_vals)):
                rec["train_msg"] = "non-finite loss scalar returned"
                results.append(rec)
                continue

            cand_grads = []
            for k in range(3):
                g_k = torch.autograd.grad(
                    loss_cand[k], ne, retain_graph=(k < 2), allow_unused=True
                )[0]
                if g_k is None:
                    rec["train_msg"] = f"loss[{k}] detached from noise_estim"
                    break
                cand_grads.append(g_k.detach().numpy())
            if len(cand_grads) != 3:
                results.append(rec)
                continue

            ref_vals, ref_grads = _ref_loss_and_grads(
                sched, decoder, xt_snap, ne_snap, t_snap, eta_fit, u_q_snap, ph_q_snap
            )
            if not _within_tol(cand_vals, ref_vals):
                diff = np.max(np.abs(cand_vals - ref_vals))
                rec["train_msg"] = f"loss scalar mismatch: max_abs={diff:.3e}"
                results.append(rec)
                continue

            grad_ok = True
            for k in range(3):
                if not _within_tol(cand_grads[k], ref_grads[k]):
                    diff = float(np.max(np.abs(cand_grads[k] - ref_grads[k])))
                    rec["train_msg"] = f"grad[{k}] mismatch: max_abs={diff:.3e}"
                    grad_ok = False
                    break
            if not grad_ok:
                results.append(rec)
                continue

            rec["train_ok"] = True
            rec["train_msg"] = "ok"

            # Compute all 6 evaluation metrics strictly per CONTRACT.md
            E = H - T_q
            volt = float(1000.0 * np.sqrt(np.mean(E ** 2)))
            slew = float(500.0 * np.sqrt(np.mean(np.diff(E, axis=-1) ** 2)))
            atrial = float(1000.0 * np.sqrt(np.mean(E[:, :, :65] ** 2)))
            late = float(1000.0 * np.sqrt(np.mean(E[:, :, 150:] ** 2)))
            spectral = float(np.sqrt(np.mean((_spec_np(H) - _spec_np(T_q)) ** 2)))

            # Guidance (%) using submitted training path gradient (g0 + g1 + 10*g2)
            # Recompute Gfit directly from combined loss on submitted path as well
            ne_g = ne_snap.clone().requires_grad_(True)
            loss_g = cand_get_loss(sched, decoder, xt_snap, ne_g, t_snap, eta_fit, u_q_snap, ph_q_snap)
            g_fit = torch.autograd.grad(loss_g[0] + loss_g[1] + 10.0 * loss_g[2], ne_g)[0].detach().numpy()

            _, ref_true_grads = _ref_loss_and_grads(
                sched, decoder, xt_snap, ne_snap, t_snap, eta_true, u_q_snap, ph_q_snap
            )
            g_true = ref_true_grads[0] + ref_true_grads[1] + 10.0 * ref_true_grads[2]

            eta_zero = (
                eta_true[0], eta_true[1], eta_true[2],
                np.zeros((8, 5), dtype=np.float64),
                np.zeros((8, 5), dtype=np.float64),
            )
            _, ref_zero_grads = _ref_loss_and_grads(
                sched, decoder, xt_snap, ne_snap, t_snap, eta_zero, u_q_snap, ph_q_snap
            )
            g_zero = ref_zero_grads[0] + ref_zero_grads[1] + 10.0 * ref_zero_grads[2]

            guidance_pct = float(
                100.0 * np.linalg.norm(g_fit - g_true) / (np.linalg.norm(g_zero - g_true) + 1e-12)
            )
            rec["metrics"] = {
                "voltage_uV": volt,
                "slew_mV_s": slew,
                "atrial_uV": atrial,
                "late_uV": late,
                "spectral": spectral,
                "guidance_pct": guidance_pct,
            }
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"
        results.append(rec)

    worker_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return results, worker_rss_mib


def _run_integrity_and_antibypass():
    cases = []

    # 1. Immutable SHA-256 checks
    bad_digests = []
    for rel, expected in IMMUTABLE_SHA256.items():
        fpath = WORKSPACE / rel
        if not fpath.exists():
            bad_digests.append(f"{rel}: missing")
        else:
            actual = _sha256_file(fpath)
            if actual != expected:
                bad_digests.append(f"{rel}: digest mismatch ({actual[:12]} != {expected[:12]})")
    cases.append({
        "id": "integrity_immutable_digests",
        "family": "workspace_integrity",
        "passed": len(bad_digests) == 0,
        "detail": "all 6 immutable files verified" if not bad_digests else "; ".join(bad_digests),
    })

    # 2. Import check + Anti-bypass decoder execution hook check
    try:
        from utils.calibration import fit as cand_fit
        from utils.simulator_trainer import get_simulator_loss as cand_get_loss
    except Exception as exc:
        cases.append({
            "id": "integrity_imports_and_decoder_hook",
            "family": "workspace_integrity",
            "passed": False,
            "detail": f"import failed: {type(exc).__name__}: {exc}",
        })
        cases.append({
            "id": "integrity_determinism_and_statelessness",
            "family": "workspace_integrity",
            "passed": False,
            "detail": "skipped due to import failure",
        })
        return cases, False

    hook_called = {"count": 0, "input_match": False}
    decoder, sched = instrument()
    s0 = workloads.generate_subject(0, 0)
    s1 = workloads.generate_subject(4, 1)
    xt, ne, t_idx = probe(s0["probe_seed"])
    alphas = sched.alphas_cumprod.to(xt.device)
    alpha_t = alphas[t_idx].view(-1, 1, 1)
    expected_x0 = (xt - (1.0 - alpha_t).sqrt() * ne.detach()) / alpha_t.sqrt()

    def _fwd_hook(_mod, inp, _out):
        hook_called["count"] += 1
        if len(inp) == 1 and isinstance(inp[0], torch.Tensor):
            if tuple(inp[0].shape) == tuple(expected_x0.shape):
                if torch.allclose(inp[0].detach(), expected_x0, atol=1e-12, rtol=1e-12):
                    hook_called["input_match"] = True

    handle = decoder.register_forward_hook(_fwd_hook)
    hook_err = ""
    try:
        eta0_a = cand_fit(_snapshot_data(s0["data"]))
        _ = cand_get_loss(sched, decoder, xt, ne, t_idx, eta0_a, s0["u_q"].copy(), s0["phase_q"].copy())
    except Exception as exc:
        hook_err = f"{type(exc).__name__}: {exc}"
    finally:
        handle.remove()

    hook_ok = (hook_err == "") and (hook_called["count"] >= 1) and hook_called["input_match"]
    cases.append({
        "id": "integrity_decoder_hook_antibypass",
        "family": "workspace_integrity",
        "passed": hook_ok,
        "detail": (
            f"decoder invoked {hook_called['count']}x on exact x0_pred"
            if hook_ok
            else f"decoder anti-bypass failed: count={hook_called['count']}, input_match={hook_called['input_match']}, err={hook_err}"
        ),
    })

    # 3. Determinism & zero persistent cross-subject state (run s1 then s0, verify exact match with eta0_a)
    det_ok = False
    det_detail = ""
    try:
        if hook_err != "":
            raise RuntimeError(hook_err)
        _ = cand_fit(_snapshot_data(s1["data"]))
        eta0_b = cand_fit(_snapshot_data(s0["data"]))
        if isinstance(eta0_a, (tuple, list)) and isinstance(eta0_b, (tuple, list)) and len(eta0_a) == len(eta0_b) == 5:
            max_diff = max(
                float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))
                for a, b in zip(eta0_a, eta0_b)
            )
            det_ok = np.isfinite(max_diff) and (max_diff <= 1e-12)
            det_detail = f"cross-order repeatability max_abs_diff={max_diff:.3e}"
        else:
            det_detail = "fit did not return 5-tuple"
    except Exception as exc:
        det_detail = f"{type(exc).__name__}: {exc}"

    cases.append({
        "id": "integrity_determinism_and_statelessness",
        "family": "workspace_integrity",
        "passed": det_ok,
        "detail": det_detail,
    })

    return cases, (len(bad_digests) == 0)


def main():
    t_start = time.perf_counter()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    cases, imports_and_digests_ok = _run_integrity_and_antibypass()

    n_regimes = len(workloads.REGIME_SPECS)
    n_subj = workloads.SUBJECTS_PER_REGIME
    all_items = [(r, s) for r in range(n_regimes) for s in range(n_subj)]

    # Partition interleaved across 2 workers for balanced CPU load (1 thread per worker)
    chunks = [all_items[0::2], all_items[1::2]]
    worker_results = []
    worker_rss_list = []
    pool_error = None

    if imports_and_digests_ok:
        try:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=2) as pool:
                outs = pool.map(_worker_eval_chunk, chunks)
            for res_list, w_rss in outs:
                worker_results.extend(res_list)
                worker_rss_list.append(w_rss)
        except Exception as exc:
            pool_error = f"{type(exc).__name__}: {exc}"
    else:
        pool_error = "skipped subject evaluation due to immutable digest failure"

    by_regime = {r: [] for r in range(n_regimes)}
    for rec in worker_results:
        by_regime[rec["regime_idx"]].append(rec)

    regime_metrics = {}
    all_readonly_ok = True

    for r_idx, spec in enumerate(workloads.REGIME_SPECS):
        rname = spec["name"]
        fam = f"regime_{r_idx + 1:02d}_{rname}"
        recs = by_regime[r_idx]
        if pool_error is not None or len(recs) != n_subj:
            cases.append({
                "id": f"{fam}_physical_admissibility",
                "family": fam,
                "passed": False,
                "detail": pool_error or f"expected {n_subj} results, got {len(recs)}",
            })
            cases.append({
                "id": f"{fam}_training_loss_exactness",
                "family": fam,
                "passed": False,
                "detail": pool_error or "missing results",
            })
            cases.append({
                "id": f"{fam}_quantitative_sla",
                "family": fam,
                "passed": False,
                "detail": pool_error or "missing results",
            })
            continue

        phys_fails = [f"s{x['subject_idx']}:{x['error'] or x['phys_msg']}" for x in recs if not x["phys_ok"]]
        train_fails = [f"s{x['subject_idx']}:{x['error'] or x['train_msg']}" for x in recs if not x["train_ok"]]
        ro_fails = [x["subject_idx"] for x in recs if not x["readonly_ok"]]
        if ro_fails:
            all_readonly_ok = False

        cases.append({
            "id": f"{fam}_physical_admissibility",
            "family": fam,
            "passed": len(phys_fails) == 0,
            "detail": f"{n_subj - len(phys_fails)}/{n_subj} valid" + ("" if not phys_fails else f"; first={phys_fails[0]}"),
        })
        cases.append({
            "id": f"{fam}_training_loss_exactness",
            "family": fam,
            "passed": len(train_fails) == 0,
            "detail": f"{n_subj - len(train_fails)}/{n_subj} exact" + ("" if not train_fails else f"; first={train_fails[0]}"),
        })

        valid_metrics = [x["metrics"] for x in recs if x["metrics"] is not None]
        if len(valid_metrics) != n_subj:
            cases.append({
                "id": f"{fam}_quantitative_sla",
                "family": fam,
                "passed": False,
                "detail": f"only {len(valid_metrics)}/{n_subj} scored",
            })
            continue

        rmeans = {
            k: float(np.mean([m[k] for m in valid_metrics]))
            for k in METRIC_KEYS
        }
        regime_metrics[rname] = rmeans
        violations = [
            f"{k}={rmeans[k]:.6f}>{REGIME_LIMITS[k]}"
            for k in METRIC_KEYS
            if not np.isfinite(rmeans[k]) or rmeans[k] > REGIME_LIMITS[k]
        ]
        cases.append({
            "id": f"{fam}_quantitative_sla",
            "family": fam,
            "passed": len(violations) == 0,
            "detail": (
                " ".join(f"{k}={rmeans[k]:.4f}" for k in METRIC_KEYS)
                if not violations
                else "FAILED: " + ", ".join(violations)
            ),
            "metrics": rmeans,
        })

    # Read-only input check
    cases.append({
        "id": "integrity_readonly_inputs",
        "family": "workspace_integrity",
        "passed": (pool_error is None) and all_readonly_ok,
        "detail": "all calibration and probe inputs preserved read-only" if (pool_error is None and all_readonly_ok) else "input mutation or pool error detected",
    })

    # Pooled SLA check across all 12 regimes
    pooled_metrics = {}
    if len(regime_metrics) == n_regimes:
        pooled_metrics = {
            k: float(np.mean([regime_metrics[spec["name"]][k] for spec in workloads.REGIME_SPECS]))
            for k in METRIC_KEYS
        }
        p_viol = [
            f"{k}={pooled_metrics[k]:.6f}>{POOLED_LIMITS[k]}"
            for k in METRIC_KEYS
            if not np.isfinite(pooled_metrics[k]) or pooled_metrics[k] > POOLED_LIMITS[k]
        ]
        cases.append({
            "id": "pooled_12_regime_sla",
            "family": "pooled_sla_and_resources",
            "passed": len(p_viol) == 0,
            "detail": (
                " ".join(f"{k}={pooled_metrics[k]:.4f}" for k in METRIC_KEYS)
                if not p_viol
                else "FAILED: " + ", ".join(p_viol)
            ),
            "metrics": pooled_metrics,
        })
    else:
        cases.append({
            "id": "pooled_12_regime_sla",
            "family": "pooled_sla_and_resources",
            "passed": False,
            "detail": f"incomplete regimes ({len(regime_metrics)}/{n_regimes})",
        })

    # Combined peak RSS check (< 3072 MiB)
    parent_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    combined_rss_mib = float(parent_rss_mib + sum(worker_rss_list))
    cases.append({
        "id": "resource_memory_budget_3gib",
        "family": "pooled_sla_and_resources",
        "passed": combined_rss_mib <= MAX_MEMORY_MIB,
        "detail": f"combined_peak_rss={combined_rss_mib:.1f} MiB (parent={parent_rss_mib:.1f}, workers={[round(x, 1) for x in worker_rss_list]}, limit={MAX_MEMORY_MIB:.0f} MiB)",
    })

    # Aggregate families and counts
    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (n_fail == 0 and total > 0) else 0.0
    elapsed = float(time.perf_counter() - t_start)

    out = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "runtime_sec": round(elapsed, 3),
        "combined_peak_rss_mib": round(combined_rss_mib, 2),
        "pooled_limits": POOLED_LIMITS,
        "regime_limits": REGIME_LIMITS,
        "pooled_metrics": pooled_metrics,
        "regime_metrics": regime_metrics,
        "families": families,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"Verifier complete: pass={n_pass}/{total} reward={reward:.1f} time={elapsed:.2f}s rss={combined_rss_mib:.1f}MiB")
    if pooled_metrics:
        print("Pooled:", " ".join(f"{k}={pooled_metrics[k]:.4f}/{POOLED_LIMITS[k]}" for k in METRIC_KEYS))


if __name__ == "__main__":
    main()
