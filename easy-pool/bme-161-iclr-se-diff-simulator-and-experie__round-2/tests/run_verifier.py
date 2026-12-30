"""Blind independent hidden verifier for causal 12-lead ECG calibration & simulator training."""
from __future__ import annotations

import hashlib
import json
import math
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
os.environ["TORCH_NUM_THREADS"] = "1"

import numpy as np
import torch

WORKSPACE = Path("/workspace")
TESTS_DIR = Path(__file__).resolve().parent
LOGS_DIR = Path("/logs/verifier")

if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from workloads import (
    CEILINGS,
    REGIME_ORDER,
    check_physical_envelope,
    generate_subject,
    make_standalone_training_probes,
    verify_generated_subject_contract,
)

IMMUTABLE_DIGESTS = {
    "engine.py": "4ec19ea46519488eea02571694ae6ad6c6f9bf9d0896016004191d550d090d09",
    "utils/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "utils/plant.py": "e14e7da304615b40648d3bbb73001daaaedb0068758cdd02c0760e8c2426a747",
    "utils/frontal.py": "35e5dae6207efb1a2aa533757262b8e15b4a3e41aed8475d1db1f5ae684c5857",
    "vae/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "vae/vae_model.py": "b5352e76c6e7b005ec9286a45f8334154fbbf399198a0627cb72b725da4d4424",
}

SUBJECTS_PER_REGIME = 96
MAX_MEMORY_LEN = 5800
MAX_RSS_MIB = 3072.0
MAX_WALL_SEC = 1200.0
LOSS_ATOL = 2e-8
LOSS_RTOL = 2e-7
DET_ATOL = 1e-12
HOOK_TOL = 1e-12
AXES = ("voltage", "slew", "response", "late", "outage", "guidance")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_instrument(decoder, sched) -> str:
    h = hashlib.sha256()
    for name, param in sorted(decoder.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(param.detach().cpu().contiguous().numpy().tobytes())
    h.update(sched.alphas_cumprod.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def make_readonly_data(data_base: dict, previous, memory: np.ndarray) -> dict:
    out = {}
    for k, v in data_base.items():
        if isinstance(v, np.ndarray):
            arr = v.copy()
            arr.setflags(write=False)
            out[k] = arr
        else:
            out[k] = v
    if previous is None:
        out["previous"] = None
    else:
        prev_ro = []
        for arr in previous:
            c = arr.copy()
            c.setflags(write=False)
            prev_ro.append(c)
        out["previous"] = tuple(prev_ro)
    mem_ro = memory.copy()
    mem_ro.setflags(write=False)
    out["memory"] = mem_ro
    return out


def validate_fit_output(res) -> tuple[bool, str, tuple | None, np.ndarray | None]:
    if not isinstance(res, tuple) or len(res) not in (5, 6):
        return False, f"fit must return 5- or 6-tuple, got {type(res).__name__} len={len(res) if hasattr(res, '__len__') else 'n/a'}", None, None
    expected_shapes = [(5,), (5,), (5,), (8, 5), (8, 5)]
    eta_copy = []
    for idx, exp_shape in enumerate(expected_shapes):
        arr = res[idx]
        if type(arr) is not np.ndarray:
            return False, f"eta[{idx}] must be plain np.ndarray, got {type(arr).__name__}", None, None
        if arr.dtype != np.float64:
            return False, f"eta[{idx}] dtype must be float64, got {arr.dtype}", None, None
        if arr.shape != exp_shape:
            return False, f"eta[{idx}] shape must be {exp_shape}, got {arr.shape}", None, None
        if not np.all(np.isfinite(arr)):
            return False, f"eta[{idx}] contains non-finite values", None, None
        eta_copy.append(np.array(arr, dtype=np.float64, copy=True))
    if len(res) == 6:
        mem = res[5]
        if type(mem) is not np.ndarray:
            return False, f"memory must be plain np.ndarray, got {type(mem).__name__}", None, None
        if mem.dtype != np.float64:
            return False, f"memory dtype must be float64, got {mem.dtype}", None, None
        if mem.ndim != 1:
            return False, f"memory must be 1D, got ndim={mem.ndim}", None, None
        if mem.size > MAX_MEMORY_LEN:
            return False, f"memory length {mem.size} exceeds {MAX_MEMORY_LEN}", None, None
        if not np.all(np.isfinite(mem)):
            return False, "memory contains non-finite values", None, None
        mem_copy = np.array(mem, dtype=np.float64, copy=True)
    else:
        mem_copy = np.empty(0, dtype=np.float64)
    return True, "", tuple(eta_copy), mem_copy


def reference_losses_from_decoded(h_dec: torch.Tensor, eta, u: np.ndarray, phase: np.ndarray, plant_mod) -> torch.Tensor:
    """Independent reference implementation of the three CONTRACT.md training losses."""
    D = float(plant_mod.FS) * (h_dec[:, :, 1:] - h_dec[:, :, :-1])
    drv = torch.as_tensor(plant_mod.drive(eta, u, phase), dtype=torch.float64)
    F = drv - h_dec[:, :, :-1]
    direct = (D - F).square().mean()

    r1 = D[:, 0] - (F[:, 1] - F[:, 2])
    r2 = D[:, 1] - (F[:, 0] + F[:, 2])
    r3 = D[:, 2] - (F[:, 1] - F[:, 0])
    r4 = D[:, 3] - (-0.5 * (F[:, 0] + F[:, 1]))
    r5 = D[:, 4] - (0.5 * (F[:, 0] - F[:, 2]))
    r6 = D[:, 5] - (0.5 * (F[:, 1] + F[:, 2]))
    frontal = torch.stack([r1, r2, r3, r4, r5, r6], dim=1).square().mean()

    h_centered = h_dec - h_dec.mean(dim=-1, keepdim=True)
    Sh = torch.log(0.05 + torch.abs(torch.fft.rfft(h_centered, n=300, dim=-1)[..., 1:25]))
    sim = torch.as_tensor(plant_mod.render(eta, u, phase), dtype=torch.float64)
    s_centered = sim - sim.mean(dim=-1, keepdim=True)
    Ss = torch.log(0.05 + torch.abs(torch.fft.rfft(s_centered, n=300, dim=-1)[..., 1:25]))
    spectral = (Sh[:, None, :, :] - Ss[None, :, :, :]).square().mean()
    return torch.stack([direct, frontal, spectral])


def evaluate_training_probe(
    get_simulator_loss,
    decoder,
    sched,
    plant_mod,
    xt: torch.Tensor,
    eps_init: torch.Tensor,
    t: torch.Tensor,
    eta_fit,
    u: np.ndarray,
    phase: np.ndarray,
    eta_true=None,
) -> tuple[bool, str, float | None]:
    """Run candidate get_simulator_loss with decoder hook, compare losses & grads to reference, and optionally compute Guidance %."""
    # Read-only copies of inputs
    eta_ro = tuple(arr.copy() for arr in eta_fit)
    for arr in eta_ro:
        arr.setflags(write=False)
    u_ro = u.copy()
    u_ro.setflags(write=False)
    phase_ro = phase.copy()
    phase_ro.setflags(write=False)

    xt_c = xt.detach().clone()
    eps_c = eps_init.detach().clone().requires_grad_(True)
    t_c = t.detach().clone()

    alpha_t = sched.alphas_cumprod[t_c].view(-1, 1, 1)
    expected_x0 = (xt_c - (1.0 - alpha_t).sqrt() * eps_c.detach()) / alpha_t.sqrt()

    hook_calls = []

    def pre_hook(_mod, inputs):
        if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
            hook_calls.append(("bad_args", None))
        else:
            hook_calls.append(("ok", inputs[0].detach().clone()))

    handle = decoder.register_forward_pre_hook(pre_hook)
    try:
        cand_loss = get_simulator_loss(sched, decoder, xt_c, eps_c, t_c, eta_ro, u_ro, phase_ro)
    except Exception as exc:
        return False, f"get_simulator_loss raised {type(exc).__name__}: {exc}", None
    finally:
        handle.remove()

    if len(hook_calls) != 1:
        return False, f"decoder must be called exactly once, got {len(hook_calls)} calls", None
    status_h, seen_x0 = hook_calls[0]
    if status_h != "ok" or seen_x0.shape != expected_x0.shape or seen_x0.dtype != torch.float64 or seen_x0.device.type != "cpu":
        return False, "decoder received invalid input tensor", None
    if not torch.allclose(seen_x0, expected_x0, atol=HOOK_TOL, rtol=HOOK_TOL):
        max_diff = float(torch.max(torch.abs(seen_x0 - expected_x0)))
        return False, f"decoder input x0 mismatch: max_abs={max_diff:.3e}", None

    if not isinstance(cand_loss, torch.Tensor):
        return False, f"loss must be torch.Tensor, got {type(cand_loss).__name__}", None
    if cand_loss.device.type != "cpu" or cand_loss.dtype != torch.float64 or cand_loss.shape != (3,):
        return False, f"loss tensor contract mismatch: device={cand_loss.device}, dtype={cand_loss.dtype}, shape={tuple(cand_loss.shape)}", None
    if not torch.all(torch.isfinite(cand_loss)):
        return False, f"candidate loss contains non-finite values: {cand_loss.tolist()}", None

    cand_grads = []
    for k in range(3):
        try:
            g = torch.autograd.grad(cand_loss[k], eps_c, retain_graph=(k < 2), allow_unused=False)[0]
        except Exception as exc:
            return False, f"autograd failed for loss[{k}]: {type(exc).__name__}: {exc}", None
        if g.device.type != "cpu" or g.dtype != torch.float64 or g.shape != eps_c.shape or not torch.all(torch.isfinite(g)):
            return False, f"invalid gradient for loss[{k}]", None
        cand_grads.append(g.detach())

    # Independent reference calculation
    eps_r = eps_init.detach().clone().requires_grad_(True)
    x0_r = (xt_c - (1.0 - alpha_t).sqrt() * eps_r) / alpha_t.sqrt()
    h_dec = decoder(x0_r).permute(0, 2, 1)
    ref_loss = reference_losses_from_decoded(h_dec, eta_fit, u, phase, plant_mod)

    for k in range(3):
        cand_v = float(cand_loss[k].detach())
        ref_v = float(ref_loss[k].detach())
        diff_s = abs(cand_v - ref_v)
        tol_s = LOSS_ATOL + LOSS_RTOL * abs(ref_v)
        if diff_s > tol_s:
            return False, f"loss[{k}] mismatch: cand={cand_v:.9g}, ref={ref_v:.9g}, diff={diff_s:.3e} > tol={tol_s:.3e}", None

    ref_grads = []
    for k in range(3):
        keep = (k < 2) or (eta_true is not None)
        gr = torch.autograd.grad(ref_loss[k], eps_r, retain_graph=keep)[0].detach()
        tol_g = LOSS_ATOL + LOSS_RTOL * torch.abs(gr)
        err_g = torch.abs(cand_grads[k] - gr)
        if bool(torch.any(err_g > tol_g)):
            worst = float(torch.max(err_g - tol_g))
            return False, f"grad(loss[{k}]) exceeded tolerance by {worst:.3e}", None
        ref_grads.append(gr)

    guidance = None
    if eta_true is not None:
        Gfit = cand_grads[0] + cand_grads[1] + 10.0 * cand_grads[2]
        true_loss = reference_losses_from_decoded(h_dec, eta_true, u, phase, plant_mod)
        Gtrue = torch.autograd.grad(true_loss[0] + true_loss[1] + 10.0 * true_loss[2], eps_r, retain_graph=True)[0].detach()
        eta_zero = (eta_true[0], eta_true[1], eta_true[2], np.zeros((8, 5), dtype=np.float64), np.zeros((8, 5), dtype=np.float64))
        zero_loss = reference_losses_from_decoded(h_dec, eta_zero, u, phase, plant_mod)
        Gzero = torch.autograd.grad(zero_loss[0] + zero_loss[1] + 10.0 * zero_loss[2], eps_r, retain_graph=False)[0].detach()
        num = float(torch.linalg.norm(Gfit - Gtrue))
        den = float(torch.linalg.norm(Gzero - Gtrue)) + 1e-12
        guidance = 100.0 * num / den

    return True, "", guidance


def _run_subject_sequence(fit_fn, subj: dict, return_commits: bool = False):
    """Run all 5 visits of a subject causally; return committed outputs or error."""
    prev_eta = None
    prev_mem = np.empty(0, dtype=np.float64)
    commits = []
    for vis in subj["visits"]:
        data = make_readonly_data(vis["data_base"], prev_eta, prev_mem)
        res = fit_fn(data)
        ok, msg, eta, mem = validate_fit_output(res)
        if not ok:
            return False, f"visit {vis['epoch']}: {msg}", commits
        env_ok, env_msg = check_physical_envelope(eta, vis["u_q"], vis["phase_q"], v_limit=5.0)
        if not env_ok:
            return False, f"visit {vis['epoch']} envelope violation: {env_msg}", commits
        commits.append((eta, mem))
        prev_eta = eta
        prev_mem = mem
    return True, "", commits


def worker_eval_subjects(task_list: list[tuple[str, int]]) -> dict:
    """Worker process evaluating a slice of independent subjects with 1 numerical thread."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["TORCH_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))
    if str(TESTS_DIR) not in sys.path:
        sys.path.insert(0, str(TESTS_DIR))

    import engine
    import utils.frontal as frontal_mod
    import utils.plant as plant_mod
    import vae.vae_model as vae_mod

    orig_refs = (
        plant_mod.drive,
        plant_mod.render,
        frontal_mod.interlead_constraint_loss,
        engine.instrument,
        engine.probe,
        vae_mod.MiniDecoderMSE.forward,
    )

    from utils.calibration import fit
    from utils.simulator_trainer import get_simulator_loss

    after_import_refs = (
        plant_mod.drive,
        plant_mod.render,
        frontal_mod.interlead_constraint_loss,
        engine.instrument,
        engine.probe,
        vae_mod.MiniDecoderMSE.forward,
    )
    monkey_patched = any(a is not b for a, b in zip(orig_refs, after_import_refs))

    decoder, sched = engine.instrument()
    inst_digest_before = digest_instrument(decoder, sched)

    results = []
    for regime_name, subj_idx in task_list:
        subj = generate_subject(regime_name, subj_idx)
        prev_eta = None
        prev_mem = np.empty(0, dtype=np.float64)
        subj_axes = {k: [] for k in AXES}
        subj_err = None

        for vis in subj["visits"]:
            v = vis["epoch"]
            data = make_readonly_data(vis["data_base"], prev_eta, prev_mem)
            try:
                res = fit(data)
            except Exception as exc:
                subj_err = f"{regime_name}[{subj_idx}] visit {v} fit exception: {type(exc).__name__}: {exc}"
                break

            ok, msg, eta, mem = validate_fit_output(res)
            if not ok:
                subj_err = f"{regime_name}[{subj_idx}] visit {v} output contract: {msg}"
                break

            env_ok, env_msg = check_physical_envelope(eta, vis["u_q"], vis["phase_q"], v_limit=5.0)
            if not env_ok:
                subj_err = f"{regime_name}[{subj_idx}] visit {v} physical envelope: {env_msg}"
                break

            H = plant_mod.render(eta, vis["u_q"], vis["phase_q"])
            E = H - vis["T_query"]
            subj_axes["voltage"].append(1000.0 * math.sqrt(float(np.mean(E ** 2))))
            subj_axes["slew"].append(500.0 * math.sqrt(float(np.mean(np.diff(E, axis=-1) ** 2))))
            subj_axes["response"].append(1000.0 * math.sqrt(float(np.mean((E[3] - E[0]) ** 2))))
            subj_axes["late"].append(1000.0 * math.sqrt(float(np.mean(E[:, :, 150:] ** 2))))
            if v > 0:
                dead_c = vis["dead_chest"]
                subj_axes["outage"].append(1000.0 * math.sqrt(float(np.mean(E[:, dead_c, :] ** 2))))

            xt, eps_t, t_idx = engine.probe(vis["probe_seed"])
            tr_ok, tr_msg, guidance = evaluate_training_probe(
                get_simulator_loss,
                decoder,
                sched,
                plant_mod,
                xt,
                eps_t,
                t_idx,
                eta,
                vis["u_q"],
                vis["phase_q"],
                eta_true=vis["eta_true"],
            )
            if not tr_ok:
                subj_err = f"{regime_name}[{subj_idx}] visit {v} training probe: {tr_msg}"
                break
            subj_axes["guidance"].append(float(guidance))

            prev_eta = eta
            prev_mem = mem

        if subj_err is not None:
            results.append(dict(regime=regime_name, subject_idx=subj_idx, ok=False, error=subj_err, means=None))
        else:
            means = {k: float(np.mean(subj_axes[k])) for k in AXES}
            results.append(dict(regime=regime_name, subject_idx=subj_idx, ok=True, error="", means=means))

    after_run_refs = (
        plant_mod.drive,
        plant_mod.render,
        frontal_mod.interlead_constraint_loss,
        engine.instrument,
        engine.probe,
        vae_mod.MiniDecoderMSE.forward,
    )
    if any(a is not b for a, b in zip(orig_refs, after_run_refs)):
        monkey_patched = True

    inst_digest_after = digest_instrument(decoder, sched)
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return dict(
        results=results,
        rss_mib=rss_mib,
        monkey_patched=monkey_patched,
        instrument_mutated=(inst_digest_before != inst_digest_after),
    )


def worker_determinism_and_probes() -> dict:
    """Isolated worker for Family 2 (standalone training probes) and Family 3 (determinism & causality)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["TORCH_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))
    if str(TESTS_DIR) not in sys.path:
        sys.path.insert(0, str(TESTS_DIR))

    import engine
    import utils.frontal as frontal_mod
    import utils.plant as plant_mod
    import vae.vae_model as vae_mod

    orig_refs = (
        plant_mod.drive,
        plant_mod.render,
        frontal_mod.interlead_constraint_loss,
        engine.instrument,
        engine.probe,
        vae_mod.MiniDecoderMSE.forward,
    )

    from utils.calibration import fit
    from utils.simulator_trainer import get_simulator_loss

    decoder, sched = engine.instrument()
    inst_digest_before = digest_instrument(decoder, sched)

    # Family 2: 4 standalone training probes
    probe_results = []
    for p in make_standalone_training_probes():
        xt, eps_t, t_idx = engine.probe(p["probe_seed"])
        ok, msg, _ = evaluate_training_probe(
            get_simulator_loss,
            decoder,
            sched,
            plant_mod,
            xt,
            eps_t,
            t_idx,
            p["eta"],
            p["u"],
            p["phase"],
            eta_true=None,
        )
        probe_results.append(dict(label=p["label"], passed=ok, detail=msg or "ok"))

    # Family 3: Determinism (A -> B -> A) and Causality (A vs A' prefix)
    subj_a = generate_subject("Axis excursion", 0, seed_override=900001)
    subj_b = generate_subject("Motion dropout", 0, seed_override=900002)
    verify_generated_subject_contract(subj_a)
    verify_generated_subject_contract(subj_b)

    # Build A' matching A on visits 0..2 with altered visits 3..4
    subj_a_alt = generate_subject("Axis excursion", 0, seed_override=900001)
    subj_other = generate_subject("Cable reseat", 0, seed_override=900003)
    subj_a_alt["visits"][3] = subj_other["visits"][3]
    subj_a_alt["visits"][4] = subj_other["visits"][4]

    det_cases = []
    try:
        ok_a1, msg_a1, com_a1 = _run_subject_sequence(fit, subj_a)
        ok_b, msg_b, _com_b = _run_subject_sequence(fit, subj_b)
        ok_a2, msg_a2, com_a2 = _run_subject_sequence(fit, subj_a)
        ok_alt, msg_alt, com_alt = _run_subject_sequence(fit, subj_a_alt)
    except Exception as exc:
        err = f"fit raised exception during determinism/causality check: {type(exc).__name__}: {exc}"
        det_cases.append(dict(id="determinism_repeat_ABA", passed=False, detail=err))
        det_cases.append(dict(id="causality_prefix_invariance", passed=False, detail=err))
        det_cases.append(dict(id="output_and_envelope_contracts", passed=False, detail=err))
    else:
        contracts_ok = ok_a1 and ok_b and ok_a2 and ok_alt
        det_cases.append(dict(
            id="output_and_envelope_contracts",
            passed=contracts_ok,
            detail="ok" if contracts_ok else "; ".join(m for m in (msg_a1, msg_b, msg_a2, msg_alt) if m),
        ))

        if ok_a1 and ok_a2:
            max_diff = 0.0
            det_ok = True
            det_msg = "ok"
            for v in range(5):
                eta1, mem1 = com_a1[v]
                eta2, mem2 = com_a2[v]
                for idx in range(5):
                    d = float(np.max(np.abs(eta1[idx] - eta2[idx])))
                    max_diff = max(max_diff, d)
                    if d > DET_ATOL:
                        det_ok = False
                        det_msg = f"visit {v} eta[{idx}] repeat diff={d:.3e} > {DET_ATOL}"
                        break
                if not det_ok:
                    break
                if mem1.shape != mem2.shape:
                    det_ok = False
                    det_msg = f"visit {v} memory shape mismatch: {mem1.shape} vs {mem2.shape}"
                    break
                if mem1.size > 0:
                    dm = float(np.max(np.abs(mem1 - mem2)))
                    max_diff = max(max_diff, dm)
                    if dm > DET_ATOL:
                        det_ok = False
                        det_msg = f"visit {v} memory repeat diff={dm:.3e} > {DET_ATOL}"
                        break
            det_cases.append(dict(
                id="determinism_repeat_ABA",
                passed=det_ok,
                detail=f"max_abs_diff={max_diff:.3e}" if det_ok else det_msg,
            ))
        else:
            det_cases.append(dict(id="determinism_repeat_ABA", passed=False, detail=msg_a1 or msg_a2))

        if ok_a1 and ok_alt:
            caus_ok = True
            caus_msg = "ok"
            max_diff_c = 0.0
            for v in range(3):
                eta1, mem1 = com_a1[v]
                eta2, mem2 = com_alt[v]
                for idx in range(5):
                    d = float(np.max(np.abs(eta1[idx] - eta2[idx])))
                    max_diff_c = max(max_diff_c, d)
                    if d > DET_ATOL:
                        caus_ok = False
                        caus_msg = f"visit {v} eta[{idx}] prefix diff={d:.3e}"
                        break
                if not caus_ok:
                    break
                if mem1.shape != mem2.shape or (mem1.size > 0 and float(np.max(np.abs(mem1 - mem2))) > DET_ATOL):
                    caus_ok = False
                    caus_msg = f"visit {v} memory prefix mismatch"
                    break
            det_cases.append(dict(
                id="causality_prefix_invariance",
                passed=caus_ok,
                detail=f"max_abs_diff={max_diff_c:.3e}" if caus_ok else caus_msg,
            ))
        else:
            det_cases.append(dict(id="causality_prefix_invariance", passed=False, detail=msg_a1 or msg_alt))

    after_refs = (
        plant_mod.drive,
        plant_mod.render,
        frontal_mod.interlead_constraint_loss,
        engine.instrument,
        engine.probe,
        vae_mod.MiniDecoderMSE.forward,
    )
    monkey_patched = any(a is not b for a, b in zip(orig_refs, after_refs))
    inst_mutated = digest_instrument(decoder, sched) != inst_digest_before
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return dict(
        probe_results=probe_results,
        det_cases=det_cases,
        monkey_patched=monkey_patched,
        instrument_mutated=inst_mutated,
        rss_mib=rss_mib,
    )


def main() -> int:
    t0 = time.monotonic()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    cases: list[dict] = []
    families: dict[str, dict] = {}

    def add_case(cid: str, family: str, passed: bool, detail: str):
        cases.append(dict(id=cid, family=family, passed=bool(passed), detail=detail))

    # --- Family 1: Integrity & Anti-Bypass (Immutable file SHA-256) ---
    integrity_ok = True
    for rel_path, expected_sha in IMMUTABLE_DIGESTS.items():
        fpath = WORKSPACE / rel_path
        if not fpath.is_file():
            add_case(f"sha256:{rel_path}", "integrity_and_antidevice", False, "missing file")
            integrity_ok = False
        else:
            actual = sha256_file(fpath)
            ok = (actual == expected_sha)
            add_case(
                f"sha256:{rel_path}",
                "integrity_and_antidevice",
                ok,
                "ok" if ok else f"sha256 mismatch: {actual} != {expected_sha}",
            )
            if not ok:
                integrity_ok = False

    for req_edit in ("utils/calibration.py", "utils/simulator_trainer.py"):
        ok = (WORKSPACE / req_edit).is_file()
        add_case(f"exists:{req_edit}", "integrity_and_antidevice", ok, "ok" if ok else "missing editable module")
        if not ok:
            integrity_ok = False

    # --- Families 2 & 3 in isolated spawned worker ---
    ctx = mp.get_context("spawn")
    try:
        with ctx.Pool(processes=1) as pool:
            f23 = pool.apply(worker_determinism_and_probes)
    except Exception as exc:
        err = f"worker_determinism_and_probes crashed: {type(exc).__name__}: {exc}"
        add_case("runtime:worker_probes_det", "integrity_and_antidevice", False, err)
        f23 = None

    monkey_ok = True
    inst_ok = True
    if f23 is not None:
        if f23["monkey_patched"]:
            monkey_ok = False
        if f23["instrument_mutated"]:
            inst_ok = False
        for pr in f23["probe_results"]:
            add_case(f"standalone_probe:{pr['label']}", "training_probes_and_gradients", pr["passed"], pr["detail"])
        for dc in f23["det_cases"]:
            add_case(dc["id"], "causality_determinism_and_contracts", dc["passed"], dc["detail"])
    else:
        add_case("standalone_probes", "training_probes_and_gradients", False, "worker crashed")
        add_case("determinism_and_causality", "causality_determinism_and_contracts", False, "worker crashed")

    # --- Families 4-7: 4 hidden acquisition regimes x 96 subjects x 5 visits across 2 workers ---
    all_tasks = [(rname, sidx) for rname in REGIME_ORDER for sidx in range(SUBJECTS_PER_REGIME)]
    slice0 = all_tasks[0::2]
    slice1 = all_tasks[1::2]

    worker_outputs = None
    try:
        with ctx.Pool(processes=2) as pool:
            worker_outputs = pool.map(worker_eval_subjects, [slice0, slice1])
    except Exception as exc:
        err = f"worker_eval_subjects crashed: {type(exc).__name__}: {exc}"
        add_case("runtime:eval_workers", "pooled_sla_and_resources", False, err)

    parent_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    worker_rss_sum = 0.0

    regime_means: dict[str, dict[str, float]] = {}
    if worker_outputs is not None:
        merged_results = []
        for wo in worker_outputs:
            worker_rss_sum += float(wo["rss_mib"])
            if wo["monkey_patched"]:
                monkey_ok = False
            if wo["instrument_mutated"]:
                inst_ok = False
            merged_results.extend(wo["results"])

        by_regime: dict[str, list[dict]] = {r: [] for r in REGIME_ORDER}
        for item in merged_results:
            by_regime[item["regime"]].append(item)

        for rname in REGIME_ORDER:
            fam_key = "regime_" + rname.lower().replace(" ", "_")
            items = by_regime[rname]
            failed_items = [x for x in items if not x["ok"]]
            if failed_items:
                sample_err = failed_items[0]["error"]
                add_case(
                    f"{fam_key}:execution_and_contracts",
                    fam_key,
                    False,
                    f"{len(failed_items)}/{len(items)} subjects failed; first: {sample_err}",
                )
                for ax in AXES:
                    add_case(f"{fam_key}:{ax}", fam_key, False, "skipped due to subject contract/runtime failure")
                families[fam_key] = dict(
                    passed=False,
                    n_subjects=len(items),
                    n_failed_subjects=len(failed_items),
                    first_error=sample_err,
                    means=None,
                    ceilings=CEILINGS[rname],
                )
            else:
                add_case(
                    f"{fam_key}:execution_and_contracts",
                    fam_key,
                    True,
                    f"all {len(items)} subjects (5 visits each) passed envelope, hook, and training checks",
                )
                means = {ax: float(np.mean([x["means"][ax] for x in items])) for ax in AXES}
                regime_means[rname] = means
                fam_pass = True
                headroom = {}
                for ax in AXES:
                    ceil_val = float(CEILINGS[rname][ax])
                    val = means[ax]
                    ok_ax = (val <= ceil_val)
                    hr_pct = 100.0 * (ceil_val - val) / ceil_val
                    headroom[ax] = round(hr_pct, 2)
                    add_case(
                        f"{fam_key}:{ax}",
                        fam_key,
                        ok_ax,
                        f"mean={val:.6f} <= ceil={ceil_val:.6f} (headroom={hr_pct:.2f}%)",
                    )
                    if not ok_ax:
                        fam_pass = False
                families[fam_key] = dict(
                    passed=fam_pass,
                    n_subjects=len(items),
                    n_failed_subjects=0,
                    means=means,
                    ceilings=CEILINGS[rname],
                    headroom_pct=headroom,
                )
    else:
        for rname in REGIME_ORDER:
            fam_key = "regime_" + rname.lower().replace(" ", "_")
            add_case(f"{fam_key}:execution", fam_key, False, "eval workers crashed")
            families[fam_key] = dict(passed=False, means=None, ceilings=CEILINGS[rname])

    add_case("antidevice:no_monkey_patch", "integrity_and_antidevice", monkey_ok, "ok" if monkey_ok else "immutable module symbol mutated")
    add_case("antidevice:instrument_immutable", "integrity_and_antidevice", inst_ok, "ok" if inst_ok else "decoder weights or schedule mutated")

    # --- Family 8: Pooled SLA & Resource Budget ---
    total_rss_mib = parent_rss_mib + worker_rss_sum
    elapsed_sec = time.monotonic() - t0

    pooled_means = None
    pooled_headroom = {}
    pooled_sla_ok = False
    if len(regime_means) == len(REGIME_ORDER):
        pooled_means = {ax: float(np.mean([regime_means[r][ax] for r in REGIME_ORDER])) for ax in AXES}
        pooled_sla_ok = True
        for ax in AXES:
            ceil_val = float(CEILINGS["Pooled"][ax])
            val = pooled_means[ax]
            ok_ax = (val <= ceil_val)
            hr_pct = 100.0 * (ceil_val - val) / ceil_val
            pooled_headroom[ax] = round(hr_pct, 2)
            add_case(
                f"pooled:{ax}",
                "pooled_sla_and_resources",
                ok_ax,
                f"pooled={val:.6f} <= ceil={ceil_val:.6f} (headroom={hr_pct:.2f}%)",
            )
            if not ok_ax:
                pooled_sla_ok = False
    else:
        for ax in AXES:
            add_case(f"pooled:{ax}", "pooled_sla_and_resources", False, "incomplete regime evaluation")

    rss_ok = total_rss_mib <= MAX_RSS_MIB
    time_ok = elapsed_sec <= MAX_WALL_SEC
    add_case(
        "resources:peak_rss_mib",
        "pooled_sla_and_resources",
        rss_ok,
        f"sum_rss={total_rss_mib:.2f} MiB (parent={parent_rss_mib:.2f}, workers={worker_rss_sum:.2f}) <= {MAX_RSS_MIB:.1f} MiB",
    )
    add_case(
        "resources:wall_time_sec",
        "pooled_sla_and_resources",
        time_ok,
        f"elapsed={elapsed_sec:.2f} s <= {MAX_WALL_SEC:.1f} s",
    )

    # Populate remaining family summaries
    for fam_name in (
        "integrity_and_antidevice",
        "training_probes_and_gradients",
        "causality_determinism_and_contracts",
        "pooled_sla_and_resources",
    ):
        fc = [c for c in cases if c["family"] == fam_name]
        fam_entry = dict(
            passed=all(c["passed"] for c in fc) and len(fc) > 0,
            total=len(fc),
            pass_count=sum(1 for c in fc if c["passed"]),
            fail_count=sum(1 for c in fc if not c["passed"]),
        )
        if fam_name == "pooled_sla_and_resources":
            fam_entry["means"] = pooled_means
            fam_entry["ceilings"] = CEILINGS["Pooled"]
            fam_entry["headroom_pct"] = pooled_headroom
            fam_entry["peak_rss_mib"] = round(total_rss_mib, 2)
            fam_entry["elapsed_sec"] = round(elapsed_sec, 2)
        families[fam_name] = fam_entry

    total_n = len(cases)
    pass_n = sum(1 for c in cases if c["passed"])
    fail_n = total_n - pass_n
    all_passed = (fail_n == 0 and total_n > 0)
    reward = 1.0 if all_passed else 0.0

    report = dict(
        reward=reward,
        runtime_sec=round(elapsed_sec, 3),
        peak_rss_mib=round(total_rss_mib, 2),
        counts=dict(total=total_n, **{"pass": pass_n}, fail=fail_n),
        families=families,
        cases=cases,
    )

    (LOGS_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (LOGS_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(
        f"VERIFIER SUMMARY: reward={reward:.1f} pass={pass_n}/{total_n} "
        f"rss={total_rss_mib:.1f}MiB time={elapsed_sec:.2f}s"
    )
    if pooled_means is not None:
        print("POOLED MEANS:", {k: round(v, 4) for k, v in pooled_means.items()})
        print("POOLED HEADROOM %:", pooled_headroom)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        tb = traceback.format_exc()
        fallback = dict(
            reward=0.0,
            counts={"total": 1, "pass": 0, "fail": 1},
            families={"verifier_crash": {"passed": False, "error": str(exc)}},
            cases=[{"id": "verifier:exception", "family": "verifier_crash", "passed": False, "detail": tb}],
        )
        (LOGS_DIR / "results.json").write_text(json.dumps(fallback, indent=2) + "\n", encoding="utf-8")
        (LOGS_DIR / "reward.txt").write_text("0.0\n", encoding="utf-8")
        print(f"VERIFIER CRASH: {exc}", file=sys.stderr)
        sys.exit(0)
