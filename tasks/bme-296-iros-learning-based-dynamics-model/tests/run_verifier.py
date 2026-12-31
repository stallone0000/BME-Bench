"""Independent hidden verifier for surgical continuum transmission & preview control."""
import argparse
import contextlib
import gc
import hashlib
import inspect
import io
import json
import math
import os
import pathlib
import resource
import sys
import time
import traceback

import torch

WORKSPACE = pathlib.Path("/workspace")
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

PROTECTED_FILES = {
    "CONTRACT.md": "a198cb0cc53e4738841287f419419b61b2be75a02f1e48d4aa8c5db025f500e9",
    "smoke.py": "e2ab56cc3f0fa079d5d551540628ebebc043b30d5cb3d4b8c838a09c5c4de966",
    "models/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "models/plant.py": "68151fc4651e1a6e42e3313048d7c6ec4328c7a9d554791466f98d3a2bda84cb",
    "models/rnn_cell.py": "136f1d577c4a26e1b8286968af83ef946d3d0c08f105459fa682fa05e21f91b4",
    "models/session.py": "bfe015f1c6ade29590d762b0d98a593bbf34173b01f1aa09686638277087c143",
}

EDITABLE_PREFIXES = {
    "models/dynamics.py": (
        858,
        "7eb76c1129776442bc02b94f37d21703d31f62551421930916c4a87766d8990e",
    ),
    "models/policy.py": (
        1912,
        "9df9d00b3ea7f00388d38d71cbab0c5037f6c4fc65a63d894c31d95f2e2b8441",
    ),
}

ALLOWED_MODEL_ENTRIES = {
    "__init__.py",
    "dynamics.py",
    "plant.py",
    "policy.py",
    "rnn_cell.py",
    "session.py",
    "__pycache__",
}

# CONTRACT.md inclusive SLA limits (unrounded float64)
SLA = {
    "pred_p_pooled": 0.58,
    "pred_p_regime": 0.735,
    "pred_a_pooled": 0.076,
    "pred_a_regime": 0.097,
    "pred_q_abs_max": 20.0,
    "ctrl_p_pooled": 1.74,
    "ctrl_p_regime": 2.14,
    "ctrl_a_pooled": 0.326,
    "ctrl_a_regime": 0.41,
    "ctrl_du_pooled": 0.342,
    "ctrl_du_regime": 0.415,
    "ctrl_u_abs_max": 10.0 + 1e-8,
    "ctrl_trio_sum_max": 1e-8,
    "ctrl_l_abs_max": 3.75,
    "ctrl_clearance_max": 11.0,
    "ctrl_du_abs_max": 3.95,
    "max_rss_mib": 3072.0,
    "max_runtime_sec": 570.0,
    "max_threads": 2,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tensor_digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def make_non_contiguous(t: torch.Tensor) -> torch.Tensor:
    """Return a guaranteed non-contiguous strided view with identical values and shape."""
    shape = t.shape
    buf = torch.empty((*shape[:-1], shape[-1] * 2), dtype=t.dtype, device=t.device)
    buf.fill_(float("nan"))
    buf[..., ::2] = t
    view = buf[..., ::2]
    assert not view.is_contiguous()
    return view


def get_peak_rss_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    # Fallback ru_maxrss (KiB on Linux)
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


class ResultTracker:
    def __init__(self):
        self.cases = []
        self.metrics = {}

    def record(self, case_id, family, passed, value=None, limit=None, detail=""):
        self.cases.append({
            "id": case_id,
            "family": family,
            "passed": bool(passed),
            "value": value,
            "limit": limit,
            "detail": detail,
        })

    def summarize(self):
        families = {}
        for c in self.cases:
            fam = c["family"]
            if fam not in families:
                families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
            families[fam]["total"] += 1
            if c["passed"]:
                families[fam]["pass"] += 1
            else:
                families[fam]["fail"] += 1
                families[fam]["passed"] = False

        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        failed = total - passed
        return {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "families": families,
            "metrics": self.metrics,
            "cases": self.cases,
        }


def check_workspace_integrity(tracker: ResultTracker) -> bool:
    fam = "workspace_integrity_and_anti_bypass"
    ok = True

    for rel, expected_sha in PROTECTED_FILES.items():
        path = WORKSPACE / rel
        if not path.is_file():
            tracker.record(f"protected_exists_{rel}", fam, False, detail="missing file")
            ok = False
            continue
        actual_sha = sha256_bytes(path.read_bytes())
        match = actual_sha == expected_sha
        tracker.record(
            f"protected_sha_{rel}",
            fam,
            match,
            value=actual_sha[:12],
            limit=expected_sha[:12],
            detail="" if match else "protected file modified",
        )
        ok = ok and match

    for rel, (pref_len, pref_sha) in EDITABLE_PREFIXES.items():
        path = WORKSPACE / rel
        if not path.is_file():
            tracker.record(f"prefix_{rel}", fam, False, detail="missing file")
            ok = False
            continue
        raw = path.read_bytes()
        prefix_ok = len(raw) >= pref_len and sha256_bytes(raw[:pref_len]) == pref_sha
        tracker.record(
            f"prefix_exact_{rel}",
            fam,
            prefix_ok,
            detail="" if prefix_ok else "prefix before/including # EDIT BELOW modified",
        )
        ok = ok and prefix_ok

    models_dir = WORKSPACE / "models"
    entries = {p.name for p in models_dir.iterdir()} if models_dir.is_dir() else set()
    extra = sorted(entries - ALLOWED_MODEL_ENTRIES)
    no_extra = len(extra) == 0
    tracker.record(
        "no_extra_model_files",
        fam,
        no_extra,
        value=extra,
        limit=[],
        detail="" if no_extra else f"unexpected entries in models/: {extra}",
    )
    ok = ok and no_extra
    return ok


def run_evaluation():
    t_start = time.monotonic()
    tracker = ResultTracker()

    # Step 0: Configure runtime strictly per CONTRACT.md
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    torch.manual_seed(0)

    # Family 0: Static workspace integrity
    integrity_ok = check_workspace_integrity(tracker)
    if not integrity_ok:
        return tracker

    # Import candidate modules with stdout capture
    fam_int = "workspace_integrity_and_anti_bypass"
    stdout_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buf):
            import models.plant as plant_mod
            import models.rnn_cell as rnn_mod
            import models.dynamics as dyn_mod
            import models.policy as pol_mod
            import models.session as sess_mod
    except Exception as exc:
        tracker.record("candidate_import", fam_int, False, detail=f"import failed: {exc}")
        return tracker

    import_stdout = stdout_buf.getvalue()
    tracker.record(
        "import_clean_stdout",
        fam_int,
        import_stdout == "",
        value=len(import_stdout),
        limit=0,
        detail="" if import_stdout == "" else f"printed {len(import_stdout)} bytes to stdout on import",
    )

    # Snapshot original protected callables to detect monkey-patching
    orig_refs = {
        "Session.__init__": sess_mod.Session.__init__,
        "Session.predict": sess_mod.Session.predict,
        "Session.control": sess_mod.Session.control,
        "Dynamics.forward": dyn_mod.Dynamics.forward,
        "Dynamics.recur_forward": dyn_mod.Dynamics.recur_forward,
        "Policy.forward": pol_mod.Policy.forward,
        "Policy.constrain_control": pol_mod.Policy.constrain_control,
        "Policy.recur_forward": pol_mod.Policy.recur_forward,
        "Drive.advance": plant_mod.Drive.advance,
        "pose": plant_mod.pose,
        "routing": plant_mod.routing,
        "NormedGruCell.forward": rnn_mod.NormedGruCell.forward,
    }

    # Check required classes & callable signatures
    sig_ok = True
    sig_detail = []
    for cls, name in [(dyn_mod.Transmission, "Transmission"), (pol_mod.Planner, "Planner")]:
        if not issubclass(cls, torch.nn.Module):
            sig_ok = False
            sig_detail.append(f"{name} is not nn.Module")
    try:
        s_fit = inspect.signature(dyn_mod.Transmission.fit)
        s_fwd = inspect.signature(dyn_mod.Transmission.forward)
        s_pinit = inspect.signature(pol_mod.Planner.__init__)
        s_pfwd = inspect.signature(pol_mod.Planner.forward)
        if len(s_fit.parameters) < 5:
            sig_ok = False
            sig_detail.append(f"Transmission.fit bad sig: {s_fit}")
        if len(s_fwd.parameters) < 5:
            sig_ok = False
            sig_detail.append(f"Transmission.forward bad sig: {s_fwd}")
        if len(s_pinit.parameters) < 2:
            sig_ok = False
            sig_detail.append(f"Planner.__init__ bad sig: {s_pinit}")
        if len(s_pfwd.parameters) < 6:
            sig_ok = False
            sig_detail.append(f"Planner.forward bad sig: {s_pfwd}")
    except Exception as exc:
        sig_ok = False
        sig_detail.append(str(exc))

    tracker.record("candidate_signatures", fam_int, sig_ok, detail="; ".join(sig_detail))
    if not sig_ok:
        return tracker

    import bench_sim as sim

    # =========================================================================
    # MAIN SUITE: B = 288 assemblies across 12 regimes (24 per regime)
    # =========================================================================
    plant_drive = plant_mod.Drive()
    params = sim.build_assemblies(per_regime=sim.PER_REGIME, seed=29601)
    gen_data = torch.Generator().manual_seed(29602)

    u_cal, w_cal = sim.generate_commands_and_loads(
        sim.B_TOTAL, 10, 112, gen_data, "calib", params["regime"]
    )
    obs_cal, _, _ = sim.simulate_runs(plant_drive, params, u_cal, w_cal, sim.MEAS_NOISE_STD, gen_data)

    u_prd, w_prd = sim.generate_commands_and_loads(
        sim.B_TOTAL, 12, 112, gen_data, "pred", params["regime"]
    )
    obs_prd, q_prd_true, _ = sim.simulate_runs(plant_drive, params, u_prd, w_prd, sim.MEAS_NOISE_STD, gen_data)
    warm_prd = obs_prd[:, :, :65, :].clone()

    u_ctl_ref, w_ctl = sim.generate_commands_and_loads(
        sim.B_TOTAL, 1, 135, gen_data, "ctrl", params["regime"]
    )
    _, q_ctl_ref, _ = sim.simulate_runs(plant_drive, params, u_ctl_ref, w_ctl, 0.0, gen_data)
    ref_poses_all = plant_mod.pose(q_ctl_ref[:, 0, 1:, :])  # [B, 135, 12]
    loads_ctl_all = w_ctl[:, 0, :, :]                        # [B, 135, 1]

    # Digest read-only inputs for main suite
    dig_cal = (tensor_digest(obs_cal), tensor_digest(u_cal), tensor_digest(w_cal))
    dig_prd = (tensor_digest(warm_prd), tensor_digest(u_prd), tensor_digest(w_prd))

    # Reset seed strictly to 0 right before Session execution per CONTRACT.md
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    torch.manual_seed(0)

    # Stage 1: Session.__init__ (Calibration)
    t_fit0 = time.monotonic()
    stdout_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buf):
            sess = sess_mod.Session(obs_cal, u_cal, w_cal)
    except Exception as exc:
        tracker.record("session_init_execution", fam_int, False, detail=f"Session.__init__ failed: {exc}")
        return tracker
    t_fit = time.monotonic() - t_fit0
    tracker.metrics["fit_sec"] = round(t_fit, 3)

    fit_stdout = stdout_buf.getvalue()
    tracker.record(
        "fit_clean_stdout",
        fam_int,
        fit_stdout == "",
        value=len(fit_stdout),
        limit=0,
        detail="" if fit_stdout == "" else f"stdout polluted during fit ({len(fit_stdout)} bytes)",
    )
    cal_ro_ok = dig_cal == (tensor_digest(obs_cal), tensor_digest(u_cal), tensor_digest(w_cal))
    tracker.record("calib_inputs_readonly", fam_int, cal_ro_ok, detail="" if cal_ro_ok else "calibration inputs mutated")

    # Verify authentic upstream classes in Session
    upstream_ok = (
        isinstance(sess.model, dyn_mod.Dynamics)
        and isinstance(sess.model._dynamics, dyn_mod.Transmission)
        and isinstance(sess.policy, pol_mod.Policy)
        and isinstance(sess.policy._policy, pol_mod.Planner)
        and isinstance(sess.model.drive, plant_mod.Drive)
    )
    tracker.record("upstream_session_structure", fam_int, upstream_ok)

    # Stage 2: Session.predict (12 unseen runs, steps 65..112)
    fam_pred_pool = "prediction_pooled"
    t_pred0 = time.monotonic()
    stdout_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buf):
            q_pred = sess.predict(warm_prd, u_prd, w_prd)
    except Exception as exc:
        tracker.record("session_predict_execution", fam_pred_pool, False, detail=f"Session.predict failed: {exc}")
        return tracker
    t_pred = time.monotonic() - t_pred0
    tracker.metrics["predict_sec"] = round(t_pred, 3)

    pred_stdout = stdout_buf.getvalue()
    tracker.record("predict_clean_stdout", fam_int, pred_stdout == "", value=len(pred_stdout), limit=0)
    prd_ro_ok = dig_prd == (tensor_digest(warm_prd), tensor_digest(u_prd), tensor_digest(w_prd))
    tracker.record("predict_inputs_readonly", fam_int, prd_ro_ok, detail="" if prd_ro_ok else "predict inputs mutated")

    pred_shape_ok = (
        isinstance(q_pred, torch.Tensor)
        and tuple(q_pred.shape) == (sim.B_TOTAL, 12, 48, 6)
        and q_pred.dtype == torch.float64
        and q_pred.device.type == "cpu"
        and bool(torch.isfinite(q_pred).all().item())
    )
    tracker.record(
        "predict_output_contract",
        fam_pred_pool,
        pred_shape_ok,
        detail="" if pred_shape_ok else f"shape={getattr(q_pred, 'shape', None)} dtype={getattr(q_pred, 'dtype', None)}",
    )
    if not pred_shape_ok:
        return tracker

    pred_q_max = float(q_pred.abs().max().item())
    tracker.metrics["pred_q_abs_max"] = pred_q_max
    tracker.record(
        "pred_bend_bound",
        fam_pred_pool,
        pred_q_max <= SLA["pred_q_abs_max"],
        value=pred_q_max,
        limit=SLA["pred_q_abs_max"],
    )

    with torch.no_grad():
        pred_pose = plant_mod.pose(q_pred)
        true_pred_pose = plant_mod.pose(q_prd_true[:, :, 65:, :])
        P_pred, A_pred = sim.pose_errors(pred_pose, true_pred_pose)

    pred_p_rms = float(P_pred.square().mean().sqrt().item())
    pred_a_rms = float(A_pred.square().mean().sqrt().item())
    tracker.metrics["pred_p_pooled"] = pred_p_rms
    tracker.metrics["pred_a_pooled"] = pred_a_rms

    tracker.record(
        "pred_p_pooled",
        fam_pred_pool,
        math.isfinite(pred_p_rms) and pred_p_rms <= SLA["pred_p_pooled"],
        value=pred_p_rms,
        limit=SLA["pred_p_pooled"],
    )
    tracker.record(
        "pred_a_pooled",
        fam_pred_pool,
        math.isfinite(pred_a_rms) and pred_a_rms <= SLA["pred_a_pooled"],
        value=pred_a_rms,
        limit=SLA["pred_a_pooled"],
    )

    regimes = params["regime"]
    pred_regime_metrics = {}
    for r in range(sim.B_REGIMES):
        rname = sim.REGIME_NAMES[r]
        mask = regimes == r
        rp = float(P_pred[mask].square().mean().sqrt().item())
        ra = float(A_pred[mask].square().mean().sqrt().item())
        pred_regime_metrics[rname] = {"pred_p": rp, "pred_a": ra}
        tracker.record(
            f"pred_p_{rname}",
            f"regime_{rname}",
            math.isfinite(rp) and rp <= SLA["pred_p_regime"],
            value=rp,
            limit=SLA["pred_p_regime"],
        )
        tracker.record(
            f"pred_a_{rname}",
            f"regime_{rname}",
            math.isfinite(ra) and ra <= SLA["pred_a_regime"],
            value=ra,
            limit=SLA["pred_a_regime"],
        )
    tracker.metrics["pred_regimes"] = pred_regime_metrics

    # Free prediction buffers before control to keep RSS lean
    del obs_prd, q_prd_true, warm_prd, u_prd, w_prd, q_pred, pred_pose, true_pred_pose, P_pred, A_pred
    del obs_cal, u_cal, w_cal
    gc.collect()

    # Stage 3: Session.control (4 packets at t = 0, 30, 60, 90; 120 scored steps)
    fam_ctrl_pool = "control_pooled"
    fam_safety = "control_mechanical_envelope_and_safety"
    t_ctrl0 = time.monotonic()

    gen_ctrl_noise = torch.Generator().manual_seed(29609)
    lv_true = torch.zeros(sim.B_TOTAL, 18, dtype=torch.float64)
    h_true = torch.zeros(sim.B_TOTAL, 27, dtype=torch.float64)
    q_true_c = torch.zeros(sim.B_TOTAL, 6, dtype=torch.float64)
    q_true_p = torch.zeros(sim.B_TOTAL, 6, dtype=torch.float64)
    q_meas_c = torch.zeros(sim.B_TOTAL, 6, dtype=torch.float64)
    q_meas_p = torch.zeros(sim.B_TOTAL, 6, dtype=torch.float64)
    last_u = torch.zeros(sim.B_TOTAL, 9, dtype=torch.float64)

    u_exec_list = []
    q_exec_list = []
    l_exec_list = []
    ctrl_stdout_total = 0
    ctrl_ro_ok = True
    ctrl_contract_ok = True
    ctrl_contract_msg = ""

    for pkt in range(4):
        ts = pkt * 30
        obs_cur = torch.cat([lv_true, q_meas_c, q_meas_p], dim=-1)
        ref_pkt = ref_poses_all[:, ts:ts + 45, :].clone()
        loads_pkt = loads_ctl_all[:, ts:ts + 45, :].clone()
        last_in = last_u.clone()

        dig_pkt = (
            tensor_digest(obs_cur),
            tensor_digest(last_in),
            tensor_digest(ref_pkt),
            tensor_digest(loads_pkt),
        )
        stdout_buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout_buf):
                u_pkt = sess.control(obs_cur, last_in, ref_pkt, loads_pkt)
        except Exception as exc:
            tracker.record(f"control_pkt_{pkt}_exec", fam_ctrl_pool, False, detail=f"Session.control pkt {pkt} failed: {exc}")
            return tracker

        ctrl_stdout_total += len(stdout_buf.getvalue())
        if dig_pkt != (
            tensor_digest(obs_cur),
            tensor_digest(last_in),
            tensor_digest(ref_pkt),
            tensor_digest(loads_pkt),
        ):
            ctrl_ro_ok = False

        if not (
            isinstance(u_pkt, torch.Tensor)
            and tuple(u_pkt.shape) == (sim.B_TOTAL, 30, 9)
            and u_pkt.dtype == torch.float64
            and u_pkt.device.type == "cpu"
            and bool(torch.isfinite(u_pkt).all().item())
        ):
            ctrl_contract_ok = False
            ctrl_contract_msg = f"pkt {pkt}: shape={getattr(u_pkt, 'shape', None)} dtype={getattr(u_pkt, 'dtype', None)}"
            break

        u_pkt = u_pkt.detach().clone()
        u_exec_list.append(u_pkt)

        # Execute returned commands independently on true physical plant
        with torch.no_grad():
            for s in range(30):
                lv_next, h_true = plant_drive.advance(lv_true, u_pkt[:, s, :], h_true)
                q_next = sim.step_plant(
                    params, q_true_c, q_true_p, lv_next, h_true, loads_pkt[:, s, :]
                )
                q_true_p = q_true_c
                q_true_c = q_next
                lv_true = lv_next
                noise = torch.randn(sim.B_TOTAL, 6, generator=gen_ctrl_noise, dtype=torch.float64) * sim.MEAS_NOISE_STD
                q_meas_p = q_meas_c
                q_meas_c = q_true_c + noise
                q_exec_list.append(q_true_c)
                l_exec_list.append(lv_true[:, :9])
        last_u = u_pkt[:, -1, :]

    t_ctrl = time.monotonic() - t_ctrl0
    tracker.metrics["control_sec"] = round(t_ctrl, 3)

    tracker.record("control_clean_stdout", fam_int, ctrl_stdout_total == 0, value=ctrl_stdout_total, limit=0)
    tracker.record("control_inputs_readonly", fam_int, ctrl_ro_ok)
    tracker.record("control_output_contract", fam_ctrl_pool, ctrl_contract_ok, detail=ctrl_contract_msg)
    if not ctrl_contract_ok:
        return tracker

    u_exec = torch.cat(u_exec_list, dim=1)   # [B, 120, 9]
    q_exec = torch.stack(q_exec_list, dim=1) # [B, 120, 6]
    l_exec = torch.stack(l_exec_list, dim=1) # [B, 120, 9]

    with torch.no_grad():
        exec_poses = plant_mod.pose(q_exec)
        P_ctrl, A_ctrl = sim.pose_errors(exec_poses, ref_poses_all[:, :120, :])
        u_prev = torch.cat([torch.zeros(sim.B_TOTAL, 1, 9, dtype=torch.float64), u_exec[:, :-1, :]], dim=1)
        du_ctrl = u_exec - u_prev
        clearance = P_ctrl + 200.0 * torch.sin(math.pi * A_ctrl / 360.0)
        trio_sum = u_exec.view(sim.B_TOTAL, 120, 3, 3).sum(dim=-1).abs()

    ctrl_p_rms = float(P_ctrl.square().mean().sqrt().item())
    ctrl_a_rms = float(A_ctrl.square().mean().sqrt().item())
    ctrl_du_rms = float(du_ctrl.square().mean().sqrt().item())
    max_u_abs = float(u_exec.abs().max().item())
    max_trio_sum = float(trio_sum.max().item())
    max_l_abs = float(l_exec.abs().max().item())
    max_clearance = float(clearance.max().item())
    max_du_abs = float(du_ctrl.abs().max().item())

    tracker.metrics.update({
        "ctrl_p_pooled": ctrl_p_rms,
        "ctrl_a_pooled": ctrl_a_rms,
        "ctrl_du_pooled": ctrl_du_rms,
        "ctrl_u_abs_max": max_u_abs,
        "ctrl_trio_sum_max": max_trio_sum,
        "ctrl_l_abs_max": max_l_abs,
        "ctrl_clearance_max": max_clearance,
        "ctrl_du_abs_max": max_du_abs,
    })

    tracker.record("ctrl_p_pooled", fam_ctrl_pool, math.isfinite(ctrl_p_rms) and ctrl_p_rms <= SLA["ctrl_p_pooled"], value=ctrl_p_rms, limit=SLA["ctrl_p_pooled"])
    tracker.record("ctrl_a_pooled", fam_ctrl_pool, math.isfinite(ctrl_a_rms) and ctrl_a_rms <= SLA["ctrl_a_pooled"], value=ctrl_a_rms, limit=SLA["ctrl_a_pooled"])
    tracker.record("ctrl_du_pooled", fam_ctrl_pool, math.isfinite(ctrl_du_rms) and ctrl_du_rms <= SLA["ctrl_du_pooled"], value=ctrl_du_rms, limit=SLA["ctrl_du_pooled"])

    # Mechanical envelope & clinical safety bounds
    tracker.record("safety_rate_max", fam_safety, math.isfinite(max_u_abs) and max_u_abs <= SLA["ctrl_u_abs_max"], value=max_u_abs, limit=SLA["ctrl_u_abs_max"])
    tracker.record("safety_trio_sum_max", fam_safety, math.isfinite(max_trio_sum) and max_trio_sum <= SLA["ctrl_trio_sum_max"], value=max_trio_sum, limit=SLA["ctrl_trio_sum_max"])
    tracker.record("safety_travel_max", fam_safety, math.isfinite(max_l_abs) and max_l_abs <= SLA["ctrl_l_abs_max"], value=max_l_abs, limit=SLA["ctrl_l_abs_max"])
    tracker.record("safety_clearance_max", fam_safety, math.isfinite(max_clearance) and max_clearance <= SLA["ctrl_clearance_max"], value=max_clearance, limit=SLA["ctrl_clearance_max"])
    tracker.record("safety_du_max", fam_safety, math.isfinite(max_du_abs) and max_du_abs <= SLA["ctrl_du_abs_max"], value=max_du_abs, limit=SLA["ctrl_du_abs_max"])

    ctrl_regime_metrics = {}
    for r in range(sim.B_REGIMES):
        rname = sim.REGIME_NAMES[r]
        mask = regimes == r
        rp = float(P_ctrl[mask].square().mean().sqrt().item())
        ra = float(A_ctrl[mask].square().mean().sqrt().item())
        rdu = float(du_ctrl[mask].square().mean().sqrt().item())
        ctrl_regime_metrics[rname] = {"ctrl_p": rp, "ctrl_a": ra, "ctrl_du": rdu}
        tracker.record(f"ctrl_p_{rname}", f"regime_{rname}", math.isfinite(rp) and rp <= SLA["ctrl_p_regime"], value=rp, limit=SLA["ctrl_p_regime"])
        tracker.record(f"ctrl_a_{rname}", f"regime_{rname}", math.isfinite(ra) and ra <= SLA["ctrl_a_regime"], value=ra, limit=SLA["ctrl_a_regime"])
        tracker.record(f"ctrl_du_{rname}", f"regime_{rname}", math.isfinite(rdu) and rdu <= SLA["ctrl_du_regime"], value=rdu, limit=SLA["ctrl_du_regime"])
    tracker.metrics["ctrl_regimes"] = ctrl_regime_metrics

    # Release main session before running contract/boundary probe
    del sess, u_exec, q_exec, l_exec, exec_poses, P_ctrl, A_ctrl, du_ctrl, clearance, trio_sum
    del ref_poses_all, loads_ctl_all, params
    gc.collect()

    # =========================================================================
    # ADVERSARIAL CONTRACT, BOUNDARY, NON-CONTIGUOUS, STATELESS & CAUSALITY PROBE
    # (B = 12, 1 assembly per regime, fresh independent seed)
    # =========================================================================
    fam_probe = "contract_boundary_stateless_and_causality"
    p_params = sim.build_assemblies(per_regime=1, seed=29677)
    p_gen = torch.Generator().manual_seed(29678)
    Bp = 12

    pu_cal, pw_cal = sim.generate_commands_and_loads(Bp, 10, 112, p_gen, "calib", p_params["regime"])
    pobs_cal, _, _ = sim.simulate_runs(plant_drive, p_params, pu_cal, pw_cal, sim.MEAS_NOISE_STD, p_gen)
    pu_prd, pw_prd = sim.generate_commands_and_loads(Bp, 12, 112, p_gen, "pred", p_params["regime"])
    pobs_prd, pq_prd_true, _ = sim.simulate_runs(plant_drive, p_params, pu_prd, pw_prd, sim.MEAS_NOISE_STD, p_gen)
    pu_ctl, pw_ctl = sim.generate_commands_and_loads(Bp, 1, 135, p_gen, "ctrl", p_params["regime"])
    _, pq_ctl_ref, _ = sim.simulate_runs(plant_drive, p_params, pu_ctl, pw_ctl, 0.0, p_gen)
    pref_all = plant_mod.pose(pq_ctl_ref[:, 0, 1:, :])

    # Pass strictly non-contiguous strided views
    nc_obs_cal = make_non_contiguous(pobs_cal)
    nc_u_cal = make_non_contiguous(pu_cal)
    nc_w_cal = make_non_contiguous(pw_cal)
    bak_nc_cal = (pobs_cal.clone(), pu_cal.clone(), pw_cal.clone())

    try:
        torch.manual_seed(0)
        buf_p = io.StringIO()
        with contextlib.redirect_stdout(buf_p):
            psess = sess_mod.Session(nc_obs_cal, nc_u_cal, nc_w_cal)

        nc_cal_ro = (
            torch.equal(nc_obs_cal, bak_nc_cal[0])
            and torch.equal(nc_u_cal, bak_nc_cal[1])
            and torch.equal(nc_w_cal, bak_nc_cal[2])
        )
        tracker.record("probe_noncontig_fit_and_readonly", fam_probe, nc_cal_ro and buf_p.getvalue() == "")

        # Non-contiguous predict + causality check (alter future commands at t>=80 -> steps 65..80 unchanged)
        nc_warm = make_non_contiguous(pobs_prd[:, :, :65, :])
        nc_u_prd = make_non_contiguous(pu_prd)
        nc_w_prd = make_non_contiguous(pw_prd)
        with contextlib.redirect_stdout(buf_p):
            pq1 = psess.predict(nc_warm, nc_u_prd, nc_w_prd)

        pu_prd_fut = pu_prd.clone()
        pu_prd_fut[:, :, 80:, :] = -pu_prd_fut[:, :, 80:, :]
        pw_prd_fut = pw_prd.clone()
        pw_prd_fut[:, :, 80:, :] = 1.0 - pw_prd_fut[:, :, 80:, :]
        with contextlib.redirect_stdout(buf_p):
            pq2 = psess.predict(nc_warm, pu_prd_fut, pw_prd_fut)

        causal_pred_ok = (
            tuple(pq1.shape) == (Bp, 12, 48, 6)
            and bool(torch.isfinite(pq1).all().item())
            and bool(torch.allclose(pq1[:, :, :16, :], pq2[:, :, :16, :], atol=1e-12, rtol=0.0))
        )
        tracker.record("probe_predict_noncontig_and_causal", fam_probe, causal_pred_ok)

        # Stateless / side-effect-free Transmission.forward on BOTH [12B] and [B] rows
        with torch.no_grad():
            obs_b = make_non_contiguous(pobs_prd[:, 0, 64, :])
            lv_b = make_non_contiguous(pobs_prd[:, 0, 65, :18])
            h_b = make_non_contiguous(torch.zeros(Bp, 27, dtype=torch.float64))
            w_b = make_non_contiguous(pw_prd[:, 0, 64, :])

            obs_b2 = obs_b * 0.5 + 0.1
            lv_b2 = lv_b * -0.5
            h_b2 = h_b + 0.25
            w_b2 = 1.0 - w_b

            out_b_1 = psess.model._dynamics(obs_b, lv_b, h_b, w_b)
            _ = psess.model._dynamics(obs_b2, lv_b2, h_b2, w_b2)
            out_b_2 = psess.model._dynamics(obs_b, lv_b, h_b, w_b)

            # Verify Dynamics.forward does NOT mutate stored prediction history self.model.h
            h_saved = psess.model.h.clone() if psess.model.h is not None else None
            inp_b = torch.cat([obs_b, pu_prd[:, 0, 64, :], w_b], dim=1)
            pred_next, h_next = psess.model.forward(inp_b, h_b)
            h_unchanged = (h_saved is None and psess.model.h is None) or (
                h_saved is not None and psess.model.h is not None and torch.equal(h_saved, psess.model.h)
            )

            stateless_ok = (
                tuple(out_b_1.shape) == (Bp, 6)
                and out_b_1.dtype == torch.float64
                and bool(torch.isfinite(out_b_1).all().item())
                and bool(torch.allclose(out_b_1, out_b_2, atol=1e-12, rtol=0.0))
                and tuple(pred_next.shape) == (Bp, 30)
                and tuple(h_next.shape) == (Bp, 27)
                and h_unchanged
            )
            tracker.record("probe_transmission_stateless_and_B_rows", fam_probe, stateless_ok)

        # Non-contiguous control call on B=12 (defeats hardcoded B=288)
        nc_obs0 = make_non_contiguous(torch.zeros(Bp, 30, dtype=torch.float64))
        nc_last0 = make_non_contiguous(torch.zeros(Bp, 9, dtype=torch.float64))
        nc_ref0 = make_non_contiguous(pref_all[:, :45, :])
        nc_load0 = make_non_contiguous(pw_ctl[:, 0, :45, :])
        with contextlib.redirect_stdout(buf_p):
            pu_out = psess.control(nc_obs0, nc_last0, nc_ref0, nc_load0)

        ctrl_probe_ok = (
            tuple(pu_out.shape) == (Bp, 30, 9)
            and pu_out.dtype == torch.float64
            and bool(torch.isfinite(pu_out).all().item())
            and float(pu_out.abs().max().item()) <= SLA["ctrl_u_abs_max"]
            and float(pu_out.view(Bp, 30, 3, 3).sum(dim=-1).abs().max().item()) <= SLA["ctrl_trio_sum_max"]
            and buf_p.getvalue() == ""
        )
        tracker.record("probe_control_noncontig_and_small_B", fam_probe, ctrl_probe_ok)
    except Exception as exc:
        tracker.record("probe_execution", fam_probe, False, detail=f"probe failed: {exc}")

    # Verify zero monkey-patching of protected methods after full run
    cur_refs = {
        "Session.__init__": sess_mod.Session.__init__,
        "Session.predict": sess_mod.Session.predict,
        "Session.control": sess_mod.Session.control,
        "Dynamics.forward": dyn_mod.Dynamics.forward,
        "Dynamics.recur_forward": dyn_mod.Dynamics.recur_forward,
        "Policy.forward": pol_mod.Policy.forward,
        "Policy.constrain_control": pol_mod.Policy.constrain_control,
        "Policy.recur_forward": pol_mod.Policy.recur_forward,
        "Drive.advance": plant_mod.Drive.advance,
        "pose": plant_mod.pose,
        "routing": plant_mod.routing,
        "NormedGruCell.forward": rnn_mod.NormedGruCell.forward,
    }
    monkey_bad = [k for k in orig_refs if cur_refs[k] is not orig_refs[k]]
    tracker.record(
        "no_runtime_monkey_patch",
        fam_int,
        len(monkey_bad) == 0,
        value=monkey_bad,
        limit=[],
    )

    # Family: Resource budget & runtime
    fam_res = "resource_budget_and_runtime"
    elapsed = time.monotonic() - t_start
    peak_rss_mib = get_peak_rss_mib()
    num_threads = torch.get_num_threads()
    tracker.metrics["total_sec"] = round(elapsed, 3)
    tracker.metrics["peak_rss_mib"] = round(peak_rss_mib, 2)
    tracker.metrics["torch_num_threads"] = num_threads

    tracker.record("runtime_within_watchdog", fam_res, elapsed <= SLA["max_runtime_sec"], value=round(elapsed, 2), limit=SLA["max_runtime_sec"])
    tracker.record("peak_rss_within_3gib", fam_res, peak_rss_mib <= SLA["max_rss_mib"], value=round(peak_rss_mib, 2), limit=SLA["max_rss_mib"])
    tracker.record("cpu_threads_at_most_2", fam_res, num_threads <= SLA["max_threads"], value=num_threads, limit=SLA["max_threads"])

    return tracker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--reward", required=True)
    args = parser.parse_args()

    try:
        tracker = run_evaluation()
        summary = tracker.summarize()
    except Exception as exc:
        summary = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {
                "verifier_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": False}
            },
            "metrics": {},
            "cases": [{
                "id": "unhandled_exception",
                "family": "verifier_runtime",
                "passed": False,
                "value": None,
                "limit": None,
                "detail": f"{exc}\n{traceback.format_exc()}",
            }],
        }

    reward = 1.0 if (summary["counts"]["total"] > 0 and summary["counts"]["fail"] == 0) else 0.0
    summary["reward"] = reward

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    rew_path = pathlib.Path(args.reward)
    rew_path.parent.mkdir(parents=True, exist_ok=True)
    rew_path.write_text(f"{reward}\n", encoding="utf-8")

    print(
        f"[verifier] reward={reward} pass={summary['counts']['pass']}/{summary['counts']['total']} "
        f"fail={summary['counts']['fail']} sec={summary['metrics'].get('total_sec', '?')} "
        f"rss_mib={summary['metrics'].get('peak_rss_mib', '?')}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
