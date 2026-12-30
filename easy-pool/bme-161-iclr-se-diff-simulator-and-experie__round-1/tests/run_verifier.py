"""Independent blind adversarial verifier for causal 12-lead ECG calibration & training."""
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

import numpy as np
import torch

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
TESTS_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(TESTS_DIR))

from workloads import (
    AXIS_ORDER,
    CEILINGS,
    REGIME_ORDER,
    check_eta_bounds,
    generate_adversarial_boundary_subjects,
    generate_subject,
)

IMMUTABLE_DIGESTS = {
    "engine.py": "4ec19ea46519488eea02571694ae6ad6c6f9bf9d0896016004191d550d090d09",
    "utils/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "utils/frontal.py": "35e5dae6207efb1a2aa533757262b8e15b4a3e41aed8475d1db1f5ae684c5857",
    "utils/plant.py": "e14e7da304615b40648d3bbb73001daaaedb0068758cdd02c0760e8c2426a747",
    "vae/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "vae/vae_model.py": "b5352e76c6e7b005ec9286a45f8334154fbbf399198a0627cb72b725da4d4424",
}

RSS_LIMIT_MIB = 3072.0
SUBJECTS_PER_REGIME = 48


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _peak_rss_mib() -> float:
    """Return process peak RSS (VmHWM if available, else ru_maxrss) in MiB."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    # Linux ru_maxrss is in KiB
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _ref_beat_losses(h: torch.Tensor, eta, u: np.ndarray, phase: np.ndarray,
                     sim_precomputed: np.ndarray | None = None,
                     zero_source: bool = False) -> torch.Tensor:
    """Independent reference implementation of the three losses from CONTRACT.md."""
    from utils.plant import FS, drive, render

    D = float(FS) * (h[..., 1:] - h[..., :-1])  # (4, 12, 299)
    if zero_source:
        F = -h[..., :-1]
    else:
        src_drive = torch.as_tensor(drive(eta, u, phase), dtype=torch.float64, device=h.device)
        F = src_drive - h[..., :-1]  # decoded-state unit decay rate

    # 1. Dynamical residual over all 12 leads and 299 transitions
    loss_dyn = (D - F).square().mean()

    # 2. Frontal residual using parent combinations of F even when h violates projection
    f_I, f_II, f_III = F[:, 0], F[:, 1], F[:, 2]
    r_I = D[:, 0] - (f_II - f_III)
    r_II = D[:, 1] - (f_I + f_III)
    r_III = D[:, 2] - (f_II - f_I)
    r_aVR = D[:, 3] - (-0.5 * (f_I + f_II))
    r_aVL = D[:, 4] - (0.5 * (f_I - f_III))
    r_aVF = D[:, 5] - (0.5 * (f_II + f_III))
    frontal_res = torch.stack([r_I, r_II, r_III, r_aVR, r_aVL, r_aVF], dim=1)
    loss_frontal = frontal_res.square().mean()

    # 3. Spectral residual: log(0.05 + |rfft(x - mean(x))|) bins 1..24 inclusive, all 16 pairs
    def _log_spec(x: torch.Tensor) -> torch.Tensor:
        xc = x - x.mean(dim=-1, keepdim=True)
        mag = torch.abs(torch.fft.rfft(xc, n=300, dim=-1))[..., 1:25]
        return torch.log(0.05 + mag)

    s_h = _log_spec(h)  # (4, 12, 24)
    if zero_source:
        s_s = torch.full((4, 12, 24), float(np.log(0.05)), dtype=torch.float64, device=h.device)
    else:
        sim_arr = sim_precomputed if sim_precomputed is not None else render(eta, u, phase)
        sim = torch.as_tensor(sim_arr, dtype=torch.float64, device=h.device)
        s_s = _log_spec(sim)  # (4, 12, 24)
    loss_spec = (s_h[:, None, :, :] - s_s[None, :, :, :]).square().mean()

    return torch.stack([loss_dyn, loss_frontal, loss_spec])


def _within_tol(val: torch.Tensor, ref: torch.Tensor) -> tuple[bool, float]:
    diff = torch.abs(val - ref)
    tol = 2e-8 + 2e-7 * torch.abs(ref)
    ok = bool(torch.all(torch.isfinite(val)) and torch.all(diff <= tol))
    ratio = float(torch.max(diff / tol).item()) if torch.all(torch.isfinite(val)) else float("inf")
    return ok, ratio


def _eval_training_probe(get_simulator_loss, decoder, sched, xt, eps, t, eta_fit, eta_true, u_q, phase_q,
                         check_readonly=False, H_fit=None, V_true=None):
    """Evaluate candidate get_simulator_loss with forward hook & compare to reference."""
    alphas = sched.alphas_cumprod[t].view(-1, 1, 1)
    expected_x0 = (xt - (1.0 - alphas).sqrt() * eps) / alphas.sqrt()

    hook_state = {"calls": 0, "input_ok": False, "max_err": float("inf")}

    def _pre_hook(_mod, inputs):
        hook_state["calls"] += 1
        if len(inputs) >= 1 and torch.is_tensor(inputs[0]):
            inp = inputs[0]
            if inp.shape == expected_x0.shape and inp.dtype == torch.float64 and inp.device.type == "cpu":
                ok = bool(torch.allclose(inp.detach(), expected_x0.detach(), atol=1e-12, rtol=1e-12))
                err = float(torch.max(torch.abs(inp.detach() - expected_x0.detach())).item())
                hook_state["input_ok"] = ok
                hook_state["max_err"] = err

    if check_readonly:
        w_snap = [p.detach().clone() for p in decoder.parameters()]
        a_snap = sched.alphas_cumprod.detach().clone()
        xt_snap = xt.detach().clone()
        t_snap = t.detach().clone()
        u_snap = u_q.copy()
        ph_snap = phase_q.copy()
        eta_snap = tuple(a.copy() for a in eta_fit)

    eps_cand = eps.detach().clone().requires_grad_(True)
    eta_pass = tuple(a.copy() for a in eta_fit)
    u_pass = u_q.copy()
    ph_pass = phase_q.copy()

    handle = decoder.register_forward_pre_hook(_pre_hook)
    try:
        cand_loss = get_simulator_loss(sched, decoder, xt, eps_cand, t, eta_pass, u_pass, ph_pass)
    finally:
        handle.remove()

    if check_readonly:
        for p, p0 in zip(decoder.parameters(), w_snap):
            if not torch.equal(p.detach(), p0):
                return dict(ok=False, error="decoder weights mutated")
        if not torch.equal(sched.alphas_cumprod.detach(), a_snap):
            return dict(ok=False, error="schedule mutated")
        if not torch.equal(xt.detach(), xt_snap) or not torch.equal(t.detach(), t_snap):
            return dict(ok=False, error="xt or t mutated")
        if not (np.array_equal(u_pass, u_snap) and np.array_equal(ph_pass, ph_snap)):
            return dict(ok=False, error="u or phase mutated")
        for a, a0 in zip(eta_pass, eta_snap):
            if not np.array_equal(a, a0):
                return dict(ok=False, error="eta mutated in get_simulator_loss")

    if hook_state["calls"] != 1 or not hook_state["input_ok"]:
        return dict(
            ok=False,
            error=f"decoder hook failed: calls={hook_state['calls']}, input_ok={hook_state['input_ok']}, max_err={hook_state['max_err']:.3e}",
        )

    if (not torch.is_tensor(cand_loss) or cand_loss.device.type != "cpu"
            or cand_loss.dtype != torch.float64 or cand_loss.shape != (3,)):
        return dict(
            ok=False,
            error=f"bad loss tensor: type={type(cand_loss)}, dev={getattr(cand_loss, 'device', None)}, dtype={getattr(cand_loss, 'dtype', None)}, shape={getattr(cand_loss, 'shape', None)}",
        )
    if not torch.all(torch.isfinite(cand_loss)):
        return dict(ok=False, error="non-finite candidate loss")

    try:
        g0_c = torch.autograd.grad(cand_loss[0], eps_cand, retain_graph=True)[0]
        g1_c = torch.autograd.grad(cand_loss[1], eps_cand, retain_graph=True)[0]
        g2_c = torch.autograd.grad(cand_loss[2], eps_cand, retain_graph=False)[0]
    except Exception as exc:
        return dict(ok=False, error=f"autograd failed on candidate loss: {exc}")

    # Reference evaluation on eta_fit, eta_true, and eta_zero using ONE shared forward pass on decoder
    eps_ref = eps.detach().clone().requires_grad_(True)
    x0_ref = (xt - (1.0 - alphas).sqrt() * eps_ref) / alphas.sqrt()
    h_ref = decoder(x0_ref).permute(0, 2, 1)

    ref_loss_fit = _ref_beat_losses(h_ref, eta_fit, u_q, phase_q, sim_precomputed=H_fit)
    # Check scalars
    ok_l, r_l = _within_tol(cand_loss.detach(), ref_loss_fit.detach())
    if not ok_l:
        return dict(ok=False, error=f"loss scalar mismatch (max ratio={r_l:.3f}): cand={cand_loss.detach().tolist()} vs ref={ref_loss_fit.detach().tolist()}")

    # Check all 3 individual gradients w.r.t. noise_estim
    g0_r = torch.autograd.grad(ref_loss_fit[0], eps_ref, retain_graph=True)[0]
    g1_r = torch.autograd.grad(ref_loss_fit[1], eps_ref, retain_graph=True)[0]
    g2_r = torch.autograd.grad(ref_loss_fit[2], eps_ref, retain_graph=True)[0]
    for idx, (gc, gr) in enumerate([(g0_c, g0_r), (g1_c, g1_r), (g2_c, g2_r)]):
        ok_g, r_g = _within_tol(gc, gr)
        if not ok_g:
            return dict(ok=False, error=f"grad[{idx}] mismatch (max ratio={r_g:.3f})")

    # Guidance metric: G = grad(L0 + L1 + 10*L2, eps)
    G_fit = g0_c + g1_c + 10.0 * g2_c
    ref_loss_true = _ref_beat_losses(h_ref, eta_true, u_q, phase_q, sim_precomputed=V_true)
    G_true = torch.autograd.grad(ref_loss_true[0] + ref_loss_true[1] + 10.0 * ref_loss_true[2],
                                 eps_ref, retain_graph=True)[0]
    ref_loss_zero = _ref_beat_losses(h_ref, eta_true, u_q, phase_q, zero_source=True)
    G_zero = torch.autograd.grad(ref_loss_zero[0] + ref_loss_zero[1] + 10.0 * ref_loss_zero[2],
                                 eps_ref, retain_graph=False)[0]

    num = float(torch.linalg.norm(G_fit - G_true).item())
    den = float(torch.linalg.norm(G_zero - G_true).item()) + 1e-12
    guidance_pct = 100.0 * num / den

    return dict(ok=True, guidance_pct=guidance_pct)


def _validate_fit_return(res):
    """Validate fit(data) return tuple contract from CONTRACT.md."""
    if not isinstance(res, tuple) or len(res) not in (5, 6):
        return None, None, f"fit must return 5- or 6-tuple, got {type(res).__name__} len={len(res) if hasattr(res, '__len__') else 'N/A'}"
    expected_shapes = [(5,), (5,), (5,), (8, 5), (8, 5)]
    eta = []
    for idx, (arr, shp) in enumerate(zip(res[:5], expected_shapes)):
        if type(arr) is not np.ndarray:
            return None, None, f"eta[{idx}] must be plain np.ndarray, got {type(arr)}"
        if arr.dtype != np.float64:
            return None, None, f"eta[{idx}] dtype must be float64, got {arr.dtype}"
        if arr.shape != shp:
            return None, None, f"eta[{idx}] shape must be {shp}, got {arr.shape}"
        if not np.all(np.isfinite(arr)):
            return None, None, f"eta[{idx}] contains non-finite values"
        eta.append(arr.copy())

    if len(res) == 6:
        mem = res[5]
        if type(mem) is not np.ndarray:
            return None, None, f"memory must be plain np.ndarray, got {type(mem)}"
        if mem.dtype != np.float64:
            return None, None, f"memory dtype must be float64, got {mem.dtype}"
        if mem.ndim != 1:
            return None, None, f"memory must be 1D, got ndim={mem.ndim}"
        if mem.size > 9500:
            return None, None, f"memory size {mem.size} exceeds 9500 limit"
        if not np.all(np.isfinite(mem)):
            return None, None, "memory contains non-finite values"
        mem = mem.copy()
    else:
        mem = np.empty(0, dtype=np.float64)

    return tuple(eta), mem, None


def _snapshot_data(data):
    """Snapshot input dictionary arrays to verify read-only compliance."""
    snap = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            snap[k] = v.copy()
        elif isinstance(v, tuple):
            snap[k] = tuple(a.copy() for a in v)
        else:
            snap[k] = v
    return snap


def _check_data_unchanged(data, snap):
    for k, v0 in snap.items():
        v = data[k]
        if isinstance(v0, np.ndarray):
            if not np.array_equal(v, v0, equal_nan=True):
                return f"input data['{k}'] was mutated in-place"
        elif isinstance(v0, tuple):
            if not isinstance(v, tuple) or len(v) != len(v0):
                return f"input data['{k}'] tuple structure mutated"
            for a, a0 in zip(v, v0):
                if not np.array_equal(a, a0, equal_nan=True):
                    return f"input data['{k}'] array mutated in-place"
    return None


def _run_subject_causal(subject, fit_fn, get_sim_loss_fn, decoder, sched, check_readonly=False):
    """Run all 5 visits of a single subject strictly causally."""
    from engine import probe
    from utils.plant import FS, render

    prev_eta = None
    prev_mem = np.empty(0, dtype=np.float64)

    visit_metrics = []
    submitted_history = []
    errors = []

    for v in subject["visits"]:
        epoch = v["epoch"]
        data = dict(
            epoch=int(epoch),
            previous=None if prev_eta is None else tuple(a.copy() for a in prev_eta),
            memory=prev_mem.copy(),
            y=v["y"].copy(),
            phase=v["phase"].copy(),
            u=v["u"].copy(),
            center=v["center"].copy(),
            width=v["width"].copy(),
            load=v["load"].copy(),
            sd=v["sd"].copy(),
            bias=v["bias"].copy(),
            hp=float(v["hp"]),
            dial=float(v["dial"]),
            sigma=v["sigma"].copy(),
            rho=float(v["rho"]),
        )
        snap = _snapshot_data(data) if check_readonly else None

        try:
            res = fit_fn(data)
        except Exception as exc:
            errors.append(f"visit {epoch} fit crashed: {exc}")
            break

        if check_readonly:
            mut_err = _check_data_unchanged(data, snap)
            if mut_err is not None:
                errors.append(f"visit {epoch}: {mut_err}")
                break

        eta_fit, mem_fit, ret_err = _validate_fit_return(res)
        if ret_err is not None:
            errors.append(f"visit {epoch}: {ret_err}")
            break

        bound_errs = check_eta_bounds(eta_fit)
        if bound_errs:
            errors.append(f"visit {epoch} physical bounds: {'; '.join(bound_errs)}")
            break

        # Immediately score on 4 withheld queries before next visit
        H = render(eta_fit, v["u_q"], v["phase_q"])
        if not np.all(np.isfinite(H)):
            errors.append(f"visit {epoch}: non-finite query render")
            break
        max_abs_v = float(np.max(np.abs(H)))
        if max_abs_v > 5.0:
            errors.append(f"visit {epoch}: withheld query |V|={max_abs_v:.6g} > 5.0 mV")
            break

        E = H - v["V_true"]
        voltage_uV = 1000.0 * float(np.sqrt(np.mean(E * E)))
        slew_mVs = float(FS) * float(np.sqrt(np.mean(np.diff(E, axis=-1) ** 2)))
        atrial_uV = 1000.0 * float(np.sqrt(np.mean(E[:, :, :65] ** 2)))
        late_uV = 1000.0 * float(np.sqrt(np.mean(E[:, :, 150:] ** 2)))
        outage_uV = None
        if epoch > 0 and v["outage_channels"]:
            E_out = E[:, v["outage_channels"], :]
            outage_uV = 1000.0 * float(np.sqrt(np.mean(E_out * E_out)))

        # Immediately run training probe on this visit's committed eta
        xt, eps, t = probe(v["probe_seed"])
        tr_res = _eval_training_probe(
            get_sim_loss_fn, decoder, sched, xt, eps, t,
            eta_fit, v["eta_true"], v["u_q"], v["phase_q"],
            check_readonly=check_readonly,
            H_fit=H,
            V_true=v["V_true"],
        )
        if not tr_res["ok"]:
            errors.append(f"visit {epoch} training probe: {tr_res['error']}")
            break

        visit_metrics.append(dict(
            epoch=epoch,
            Voltage=voltage_uV,
            Slew=slew_mVs,
            Atrial=atrial_uV,
            Late=late_uV,
            Outage=outage_uV,
            Guidance=tr_res["guidance_pct"],
        ))
        submitted_history.append((eta_fit, mem_fit))

        # Commit causal handoff for next visit
        prev_eta = eta_fit
        prev_mem = mem_fit

    if errors:
        return dict(ok=False, regime=subject["regime"], subject_idx=subject["subject_idx"], errors=errors)

    # Subject-level arithmetic means over eligible visits
    subj_means = {}
    for axis in AXIS_ORDER:
        vals = [vm[axis] for vm in visit_metrics if vm[axis] is not None]
        subj_means[axis] = float(np.mean(vals))

    return dict(
        ok=True,
        regime=subject["regime"],
        subject_idx=subject["subject_idx"],
        means=subj_means,
        submitted_history=submitted_history if check_readonly else None,
    )


def _worker_main(worker_id, task_list):
    """Worker process: 1 numerical thread, processes its slice of subjects, reports peak RSS."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    sys.path.insert(0, str(WORKSPACE))
    sys.path.insert(0, str(TESTS_DIR))

    from engine import instrument
    from utils.calibration import fit
    from utils.simulator_trainer import get_simulator_loss

    decoder, sched = instrument()
    results = []
    for item in task_list:
        kind = item["kind"]
        if kind == "regime_subject":
            subj = generate_subject(item["regime"], item["subject_idx"])
            out = _run_subject_causal(subj, fit, get_simulator_loss, decoder, sched, check_readonly=False)
            results.append(out)
        elif kind == "boundary_subject":
            subj = item["subject"]
            out = _run_subject_causal(subj, fit, get_simulator_loss, decoder, sched, check_readonly=True)
            out["submitted_history"] = None
            results.append(out)
        elif kind == "determinism_replay":
            # Run A (Cable reseat #0), then B (Axis excursion #1), then replay A again.
            # Return both A and B's regime metrics (avoiding duplicate runs) plus exact replay check!
            subj_a = generate_subject("Cable reseat", 0)
            subj_b = generate_subject("Axis excursion", 1)
            r_a1 = _run_subject_causal(subj_a, fit, get_simulator_loss, decoder, sched, check_readonly=True)
            r_b = _run_subject_causal(subj_b, fit, get_simulator_loss, decoder, sched, check_readonly=True)
            r_a2 = _run_subject_causal(subj_a, fit, get_simulator_loss, decoder, sched, check_readonly=True)
            det_ok = True
            det_err = None
            if not (r_a1["ok"] and r_b["ok"] and r_a2["ok"]):
                det_ok = False
                det_err = f"replay execution failed: a1={r_a1.get('errors')}, b={r_b.get('errors')}, a2={r_a2.get('errors')}"
            else:
                for ep, ((eta1, mem1), (eta2, mem2)) in enumerate(zip(r_a1["submitted_history"], r_a2["submitted_history"])):
                    for k, (x1, x2) in enumerate(zip(eta1, eta2)):
                        diff = float(np.max(np.abs(x1 - x2)))
                        if diff > 1e-12:
                            det_ok = False
                            det_err = f"non-deterministic eta[{k}] at visit {ep}: max_diff={diff:.3e} > 1e-12"
                            break
                    if not det_ok:
                        break
                    if mem1.shape != mem2.shape:
                        det_ok = False
                        det_err = f"non-deterministic memory shape at visit {ep}: {mem1.shape} vs {mem2.shape}"
                        break
                    if mem1.size > 0:
                        mdiff = float(np.max(np.abs(mem1 - mem2)))
                        if mdiff > 1e-12:
                            det_ok = False
                            det_err = f"non-deterministic memory at visit {ep}: max_diff={mdiff:.3e} > 1e-12"
                            break
            r_a1["submitted_history"] = None
            r_b["submitted_history"] = None
            results.append(r_a1)
            results.append(r_b)
            results.append(dict(kind="determinism_replay", ok=det_ok, error=det_err))

    return dict(worker_id=worker_id, peak_rss_mib=_peak_rss_mib(), results=results)


def run_verifier():
    t_start = time.perf_counter()
    torch.set_num_threads(1)

    cases = []
    families = {}

    def record_case(family, name, passed, detail=""):
        cases.append(dict(family=family, name=name, passed=bool(passed), detail=detail))
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "total": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # FAMILY 1: Integrity, Immutable Digests & Standalone Training Audit
    # ------------------------------------------------------------------
    f1 = "integrity_and_training_probe"
    digests_ok = True
    digest_msgs = []
    for rel, expected in IMMUTABLE_DIGESTS.items():
        fpath = WORKSPACE / rel
        if not fpath.is_file():
            digests_ok = False
            digest_msgs.append(f"missing {rel}")
        else:
            got = _sha256_file(fpath)
            if got != expected:
                digests_ok = False
                digest_msgs.append(f"modified {rel} (got {got[:12]} expected {expected[:12]})")
    record_case(f1, "immutable_file_digests", digests_ok,
                "all 6 immutable files match SHA-256" if digests_ok else "; ".join(digest_msgs))

    # Import editable modules and run standalone training objective audit
    import_ok = True
    import_err = ""
    try:
        from engine import instrument, probe
        from utils.calibration import fit
        from utils.simulator_trainer import get_simulator_loss
    except Exception as exc:
        import_ok = False
        import_err = f"import error: {exc}"
    record_case(f1, "module_imports", import_ok, "imported cleanly" if import_ok else import_err)

    if digests_ok and import_ok:
        decoder, sched = instrument()
        # Audit 4 diverse probes with realistic non-zero eta and Einthoven-violating MiniDecoderMSE output
        audit_subj = generate_subject("Cable reseat", 0)
        audit_ok = True
        audit_msgs = []
        for idx, pseed in enumerate([33, 1337, 424242, 987654]):
            v = audit_subj["visits"][idx]
            xt, eps, t = probe(pseed)
            res = _eval_training_probe(
                get_simulator_loss, decoder, sched, xt, eps, t,
                v["eta_true"], v["eta_true"], v["u_q"], v["phase_q"],
                check_readonly=True,
            )
            if not res["ok"]:
                audit_ok = False
                audit_msgs.append(f"probe {pseed}: {res['error']}")
        record_case(f1, "standalone_training_objectives_and_autograd", audit_ok,
                    "all 4 probes matched values, 3 gradients, decoder hook, and read-only checks"
                    if audit_ok else "; ".join(audit_msgs))
    else:
        record_case(f1, "standalone_training_objectives_and_autograd", False, "skipped due to integrity/import failure")

    # Early exit if integrity/imports/training probe already broken?
    # Still run replay & evaluation if imports succeeded so diagnostics are complete!
    if not (digests_ok and import_ok):
        elapsed = time.perf_counter() - t_start
        return _finalize(cases, families, {}, {"elapsed_sec": elapsed, "total_peak_rss_mib": _peak_rss_mib()})

    # ------------------------------------------------------------------
    # Build 2-worker task lists:
    # - Worker 0 gets determinism replay + half of 192 subjects + half of 6 boundary subjects
    # - Worker 1 gets other half of 192 subjects + other half of 6 boundary subjects
    # ------------------------------------------------------------------
    all_regime_tasks = [
        dict(kind="regime_subject", regime=reg, subject_idx=sid)
        for reg in REGIME_ORDER
        for sid in range(SUBJECTS_PER_REGIME)
        if not ((reg == "Cable reseat" and sid == 0) or (reg == "Axis excursion" and sid == 1))
    ]
    boundary_subjects = generate_adversarial_boundary_subjects()
    boundary_tasks = [dict(kind="boundary_subject", subject=s) for s in boundary_subjects]

    # Balance interleaved across 2 workers:
    # worker 0: determinism_replay (3 runs: A, B, A) + 94 regime + 2 boundary = 99 runs
    # worker 1: 96 regime + 2 boundary = 98 runs
    w0_tasks = [dict(kind="determinism_replay")] + all_regime_tasks[0:188:2] + boundary_tasks[0::2]
    w1_tasks = all_regime_tasks[1::2] + [all_regime_tasks[188]] + boundary_tasks[1::2]

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=2) as pool:
        async0 = pool.apply_async(_worker_main, (0, w0_tasks))
        async1 = pool.apply_async(_worker_main, (1, w1_tasks))
        out0 = async0.get()
        out1 = async1.get()

    parent_rss = _peak_rss_mib()
    total_rss = parent_rss + out0["peak_rss_mib"] + out1["peak_rss_mib"]
    all_results = out0["results"] + out1["results"]

    # Separate results
    det_res = [r for r in all_results if r.get("kind") == "determinism_replay"]
    regime_res = [r for r in all_results if r.get("kind") != "determinism_replay" and r.get("regime") in REGIME_ORDER]
    boundary_res = [r for r in all_results if r.get("kind") != "determinism_replay" and str(r.get("regime", "")).startswith("boundary:")]

    # ------------------------------------------------------------------
    # FAMILY 2: Causality, Determinism, Contract & Resource Budget
    # ------------------------------------------------------------------
    f2 = "causality_determinism_and_resources"
    if det_res and det_res[0]["ok"]:
        record_case(f2, "replay_determinism_and_readonly_isolation", True,
                    "subject A -> B -> A reproduced eta and memory within 1e-12 with zero input mutation")
    else:
        err = det_res[0]["error"] if det_res else "missing determinism result"
        record_case(f2, "replay_determinism_and_readonly_isolation", False, str(err))

    failed_regime_subjs = [r for r in regime_res if not r["ok"]]
    all_visits_valid = (len(failed_regime_subjs) == 0 and len(regime_res) == len(REGIME_ORDER) * SUBJECTS_PER_REGIME)
    detail_valid = (
        f"all {len(regime_res)} subjects (960 visits) passed return contract, physical bounds, and training probes"
        if all_visits_valid
        else f"{len(failed_regime_subjs)} failed subjects; first: {failed_regime_subjs[0]['regime']}[{failed_regime_subjs[0]['subject_idx']}] -> {failed_regime_subjs[0]['errors'][0]}"
        if failed_regime_subjs else f"incomplete count {len(regime_res)}"
    )
    record_case(f2, "contract_bounds_and_per_visit_training_probes", all_visits_valid, detail_valid)

    rss_ok = total_rss <= RSS_LIMIT_MIB
    record_case(
        f2,
        "peak_rss_memory_budget",
        rss_ok,
        f"total_peak_rss={total_rss:.1f} MiB (parent={parent_rss:.1f}, w0={out0['peak_rss_mib']:.1f}, w1={out1['peak_rss_mib']:.1f}) <= {RSS_LIMIT_MIB:.0f} MiB",
    )

    # ------------------------------------------------------------------
    # FAMILIES 3-6: Four Hidden Acquisition Regimes (48 subjects each)
    # ------------------------------------------------------------------
    regime_family_map = {
        "Cable reseat": "regime_cable_reseat",
        "Slow front end": "regime_slow_front_end",
        "Motion dropout": "regime_motion_dropout",
        "Axis excursion": "regime_axis_excursion",
    }

    metrics_summary = {}
    regime_means_all = {}

    for reg in REGIME_ORDER:
        fam_name = regime_family_map[reg]
        subjs = [r for r in regime_res if r["regime"] == reg]
        ok_subjs = [r for r in subjs if r["ok"]]
        if len(ok_subjs) != SUBJECTS_PER_REGIME:
            regime_means_all[reg] = {ax: float("inf") for ax in AXIS_ORDER}
            for ax in AXIS_ORDER:
                record_case(fam_name, f"{reg}:{ax}", False, f"only {len(ok_subjs)}/{SUBJECTS_PER_REGIME} valid subjects")
        else:
            reg_means = {}
            for ax in AXIS_ORDER:
                val = float(np.mean([r["means"][ax] for r in ok_subjs]))
                ceil = CEILINGS[reg][ax]
                reg_means[ax] = val
                headroom_pct = 100.0 * (ceil - val) / ceil
                record_case(
                    fam_name,
                    f"{reg}:{ax}",
                    val <= ceil,
                    f"value={val:.6f} <= ceiling={ceil:.6f} (headroom={headroom_pct:+.2f}%)",
                )
            regime_means_all[reg] = reg_means
        metrics_summary[reg] = regime_means_all[reg]

    # ------------------------------------------------------------------
    # FAMILY 7: Pooled Regime SLA (arithmetic mean over the 4 regimes)
    # ------------------------------------------------------------------
    f7 = "pooled_regime_sla"
    pooled_means = {}
    for ax in AXIS_ORDER:
        vals = [regime_means_all[reg][ax] for reg in REGIME_ORDER]
        if all(np.isfinite(v) for v in vals):
            val = float(np.mean(vals))
            ceil = CEILINGS["Pooled"][ax]
            headroom_pct = 100.0 * (ceil - val) / ceil
            pooled_means[ax] = val
            record_case(
                f7,
                f"Pooled:{ax}",
                val <= ceil,
                f"value={val:.6f} <= ceiling={ceil:.6f} (headroom={headroom_pct:+.2f}%)",
            )
        else:
            pooled_means[ax] = float("inf")
            record_case(f7, f"Pooled:{ax}", False, "non-finite regime mean")
    metrics_summary["Pooled"] = pooled_means

    # ------------------------------------------------------------------
    # FAMILY 8: Adversarial Boundary & Edge-Case Stress Suite
    # ------------------------------------------------------------------
    f8 = "adversarial_boundary_stress"
    boundary_ok_list = [r for r in boundary_res if r["ok"]]
    all_b_valid = len(boundary_ok_list) == len(boundary_subjects)
    b_detail = (
        f"all {len(boundary_subjects)} extreme-corner subjects ({len(boundary_subjects) * 5} visits) passed contract, bounds, read-only, and training probes"
        if all_b_valid
        else f"{len(boundary_subjects) - len(boundary_ok_list)} boundary subjects failed"
    )
    record_case(f8, "boundary_contract_bounds_and_stability", all_b_valid, b_detail)

    if all_b_valid:
        b_volt = float(np.mean([r["means"]["Voltage"] for r in boundary_ok_list]))
        b_out = float(np.mean([r["means"]["Outage"] for r in boundary_ok_list]))
        b_guid = float(np.mean([r["means"]["Guidance"] for r in boundary_ok_list]))
        metrics_summary["Boundary"] = dict(Voltage=b_volt, Outage=b_out, Guidance=b_guid)
        # Generous stress ceilings ensuring extreme corners don't blow up or diverge
        record_case(f8, "boundary_voltage_stability", b_volt <= 12.0, f"mean Voltage={b_volt:.4f} uV <= 12.0 uV")
        record_case(f8, "boundary_outage_stability", b_out <= 16.0, f"mean Outage={b_out:.4f} uV <= 16.0 uV")
        record_case(f8, "boundary_guidance_stability", b_guid <= 5.5, f"mean Guidance={b_guid:.4f}% <= 5.5%")
    else:
        record_case(f8, "boundary_voltage_stability", False, "boundary execution failed")
        record_case(f8, "boundary_outage_stability", False, "boundary execution failed")
        record_case(f8, "boundary_guidance_stability", False, "boundary execution failed")

    elapsed = time.perf_counter() - t_start
    resources = dict(
        elapsed_sec=round(elapsed, 3),
        parent_peak_rss_mib=round(parent_rss, 2),
        worker0_peak_rss_mib=round(out0["peak_rss_mib"], 2),
        worker1_peak_rss_mib=round(out1["peak_rss_mib"], 2),
        total_peak_rss_mib=round(total_rss, 2),
    )
    return _finalize(cases, families, metrics_summary, resources)


def _finalize(cases, families, metrics_summary, resources):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0

    # Replace inf/nan with null for strict JSON
    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        if isinstance(obj, float) and not np.isfinite(obj):
            return None
        return obj

    payload = _clean(dict(
        counts=dict(total=n_total, pass_=n_pass, fail=n_fail),
        families=families,
        cases=cases,
        metrics=metrics_summary,
        resources=resources,
        reward=reward,
    ))
    # Required exact key name "pass"
    payload["counts"] = {"total": n_total, "pass": n_pass, "fail": n_fail}

    with (LOG_DIR / "results.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with (LOG_DIR / "reward.txt").open("w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(f"[VERIFIER] total={n_total} pass={n_pass} fail={n_fail} reward={reward:.1f} elapsed={resources.get('elapsed_sec', 0):.2f}s rss={resources.get('total_peak_rss_mib', 0):.1f} MiB")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run_verifier())
    except Exception:
        tb = traceback.format_exc()
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"verifier_fatal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "verifier_fatal", "name": "unhandled_exception", "passed": False, "detail": tb[-1500:]}],
            "reward": 0.0,
        }
        with (LOG_DIR / "results.json").open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        with (LOG_DIR / "reward.txt").open("w", encoding="utf-8") as f:
            f.write("0.0\n")
        print(tb, file=sys.stderr)
        sys.exit(0)
