"""Independent Blind Verifier for BME-238 (Paired Single-Cell Diffusion Profiles).

Runs offline under torch.no_grad on 2 CPU cores with 2 concurrent worker processes,
1 Torch thread each, enforcing all CONTRACT.md interface, anti-bypass, determinism,
memory, and 6-regime fidelity requirements.
"""
import json
import multiprocessing as mp
import os
import resource
import sys
import time
import traceback
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = "/workspace"
RESULTS_PATH = "/logs/verifier/results.json"
REWARD_PATH = "/logs/verifier/reward.txt"
MEM_LIMIT_MIB = 2048.0

if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

import reference as ref
import workloads as wl


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _child_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def _import_candidate():
    if WORKSPACE_DIR not in sys.path:
        sys.path.insert(0, WORKSPACE_DIR)
    import backbone
    import cell
    import diffusion
    return backbone, cell, diffusion


def _run_integrity_and_boundary_checks() -> list[dict[str, Any]]:
    cases = []

    def add_case(name: str, passed: bool, detail: str = ""):
        cases.append({
            "family": "integrity_and_boundary",
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        })

    # 1. backbone.py byte-identical SHA-256
    bb_path = os.path.join(WORKSPACE_DIR, "backbone.py")
    if not os.path.isfile(bb_path):
        add_case("backbone_sha256", False, "backbone.py missing")
        return cases
    actual_sha = ref.file_sha256(bb_path)
    add_case(
        "backbone_sha256",
        actual_sha == ref.BACKBONE_SHA256,
        f"sha256={actual_sha}",
    )

    try:
        backbone, cell_mod, diff_mod = _import_candidate()
    except Exception as exc:
        add_case("module_import", False, f"import failed: {exc}")
        return cases
    add_case("module_import", True, "imported backbone, cell, diffusion")

    # 2. Inheritance checks
    Profile = getattr(diff_mod, "Profile", None)
    Cell = getattr(cell_mod, "Cell", None)
    inh_ok = (
        isinstance(Profile, type)
        and issubclass(Profile, backbone.GaussianDiffusion)
        and isinstance(Cell, type)
        and issubclass(Cell, backbone.CrossAttentionBlock_cell)
    )
    add_case("class_inheritance", inh_ok, f"Profile={Profile}, Cell={Cell}")
    if not inh_ok:
        return cases

    # 3. Inherited operators intact (q_sample and _forward)
    rng = np.random.default_rng(7001)
    with torch.no_grad():
        try:
            p = Profile()
            x0 = torch.from_numpy(rng.standard_normal((4, 24)))
            n0 = torch.from_numpy(rng.standard_normal((4, 24)))
            t0 = torch.tensor([999, 500, 123, 0], dtype=torch.int64)
            q_cand = p.q_sample(x0, t0, n0)
            q_ref = ref.ref_q_sample(x0, t0, n0)
            q_err = float((q_cand - q_ref).abs().max().item())

            b = Cell().double().eval()
            wl.load_block_weights(b, wl.make_block_weights(rng, 0.31, -0.27, 0.8, -0.8))
            vr = torch.from_numpy(rng.standard_normal((3, 1, 24)))
            va = torch.from_numpy(rng.standard_normal((3, 1, 24)))
            out_cand = b._forward(vr, va)
            out_ref = ref.ref_dense_forward(vr[:, 0, :], va[:, 0, :], b)
            f_err = max(float((c - r).abs().max().item()) for c, r in zip(out_cand, out_ref))
            ok = q_err <= 1e-13 and f_err <= 1e-13
            add_case("inherited_operators_intact", ok, f"q_err={q_err:.2e}, fwd_err={f_err:.2e}")
        except Exception as exc:
            add_case("inherited_operators_intact", False, f"exception: {exc}")

    # 4. Profile.path preservation probes (N in {8,12,24}, T in {2..5}, endpoints 0 and 999, random/constant/zero)
    with torch.no_grad():
        try:
            max_path_err = 0.0
            probe_configs = [
                (8, [999, 0], "random"),
                (8, [50, 2], "constant"),
                (8, [999, 400, 0], "zero"),
                (12, [999, 500, 0], "random"),
                (12, [700, 350, 100, 0], "constant"),
                (12, [999, 800, 400, 100, 0], "zero"),
                (24, [999, 600, 250, 40, 0], "random"),
                (24, [500, 250, 100, 20, 0], "constant"),
                (24, [999, 0], "zero"),
            ]
            for N, sched, kind in probe_configs:
                p = Profile()
                steps = torch.tensor(sched, dtype=torch.int64)
                if kind == "random":
                    clean = torch.from_numpy(rng.standard_normal(N))
                    noise = torch.from_numpy(rng.standard_normal(N))
                elif kind == "constant":
                    clean = torch.full((N,), 3.7, dtype=torch.float64)
                    noise = torch.full((N,), -1.2, dtype=torch.float64)
                else:
                    clean = torch.zeros(N, dtype=torch.float64)
                    noise = torch.zeros(N, dtype=torch.float64)
                out = p.path(clean, noise, steps)
                expect = ref.ref_path(clean, noise, steps)
                if (
                    not isinstance(out, torch.Tensor)
                    or out.device.type != "cpu"
                    or out.dtype != torch.float64
                    or tuple(out.shape) != (len(sched), N)
                    or not bool(torch.isfinite(out).all().item())
                ):
                    raise ValueError(f"path invalid output for {(N, sched, kind)}")
                err = float((out - expect).abs().max().item())
                if err > max_path_err:
                    max_path_err = err
            add_case("profile_path_preservation", max_path_err <= 1e-12, f"max_err={max_path_err:.2e}")
        except Exception as exc:
            add_case("profile_path_preservation", False, f"exception: {exc}")

    return cases


def _run_planning_and_execution_probes() -> list[dict[str, Any]]:
    cases = []

    def add_case(name: str, passed: bool, detail: str = ""):
        cases.append({
            "family": "planning_and_execution_probes",
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        })

    try:
        backbone, cell_mod, diff_mod = _import_candidate()
        Profile = diff_mod.Profile
        Cell = cell_mod.Cell
    except Exception as exc:
        add_case("probe_import", False, str(exc))
        return cases

    rng = np.random.default_rng(7002)

    # 1. Centered planning probes WITHOUT prior calibrate: (2,8,3) min_inc=1, (3,12,5) min_inc=4, (5,24,8) min_inc=4
    # Includes standard, ties, near-zero variance, and varied live signs/magnitudes
    with torch.no_grad():
        plan_specs = [
            ("plan_2_8_3_std", 2, 8, 3, 1, "std", (0.25, -0.35, 0.8, -0.8)),
            ("plan_2_8_3_ties", 2, 8, 3, 1, "ties", (-0.45, 0.15, -0.8, 0.8)),
            ("plan_2_8_3_nearzero", 2, 8, 3, 1, "nearzero", (0.15, 0.45, 0.8, 0.8)),
            ("plan_3_12_5_std", 3, 12, 5, 4, "std", (-0.33, -0.29, -0.8, -0.8)),
            ("plan_3_12_5_ties", 3, 12, 5, 4, "ties", (0.40, 0.18, 0.8, -0.8)),
            ("plan_3_12_5_nearzero", 3, 12, 5, 4, "nearzero", (-0.20, 0.42, -0.8, 0.8)),
            ("plan_5_24_8_std", 5, 24, 8, 4, "std", (0.37, -0.41, 0.8, 0.8)),
            ("plan_5_24_8_ties", 5, 24, 8, 4, "ties", (-0.15, -0.45, -0.8, -0.8)),
            ("plan_5_24_8_nearzero", 5, 24, 8, 4, "nearzero", (0.44, 0.16, 0.8, -0.8)),
        ]
        for cname, T, N, deg, min_inc, kind, (cR, cA, gR, gA) in plan_specs:
            try:
                p = Profile()  # Fresh instance, NO calibrate called
                b = Cell().double().eval()
                wl.load_block_weights(b, wl.make_block_weights(rng, cR, cA, gR, gA))
                if kind == "std":
                    xr = F.layer_norm(torch.from_numpy(rng.standard_normal((T, N))), (N,), eps=1e-8)
                    xa = F.layer_norm(torch.from_numpy(rng.standard_normal((T, N))), (N,), eps=1e-8)
                elif kind == "ties":
                    base_r = np.repeat(rng.standard_normal((T, N // 2)), 2, axis=1)
                    base_a = np.repeat(rng.standard_normal((T, N // 2)), 2, axis=1)
                    xr = F.layer_norm(torch.from_numpy(base_r), (N,), eps=1e-8)
                    xa = F.layer_norm(torch.from_numpy(base_a), (N,), eps=1e-8)
                else:
                    xr = torch.from_numpy(rng.normal(0.0, 1e-9, size=(T, N)))
                    xr = xr - xr.mean(dim=-1, keepdim=True)
                    xa = torch.zeros((T, N), dtype=torch.float64)
                    xa[0, 0] = 1e-10
                    xa[0, 1] = -1e-10
                xr_snap, xa_snap = xr.clone(), xa.clone()
                sd_snap = {k: v.clone() for k, v in b.state_dict().items()}
                W = p.plan(b, xr, xa, deg)
                err_msg = ref.check_plan_invariants(W, N, deg, min_inc)
                if err_msg is not None:
                    raise ValueError(err_msg)
                if not (torch.equal(xr, xr_snap) and torch.equal(xa, xa_snap)):
                    raise ValueError("plan mutated inputs")
                for k, v in b.state_dict().items():
                    if not torch.equal(v, sd_snap[k]):
                        raise ValueError(f"plan mutated block parameter {k}")
                # Verify sparse executes cleanly on this W too
                out = b.sparse(xr, xa, W)
                s_err = ref.check_sparse_outputs(out, (T, N))
                if s_err is not None:
                    raise ValueError(s_err)
                r_ref = ref.ref_sparse_step(xr, xa, W, cR, cA, gR, gA)
                diff = max(float((c - r).abs().max().item()) for c, r in zip(out, r_ref))
                if diff > 1e-8:
                    raise ValueError(f"sparse max abs err {diff:.3e} > 1e-8")
                add_case(cname, True, f"sparse_err={diff:.2e}")
            except Exception as exc:
                add_case(cname, False, str(exc))

    # 2. Execution probes: B in {1, 2, 3, 5}, independent feasible W (N=12, deg=4),
    # changed live params & signs, noncentered high-var inputs, batch perm & single-row <= 1e-12, FD <= 1e-7
    with torch.no_grad():
        try:
            W_indep = wl.make_feasible_W(rng, 12, 4)
            inv_err = ref.check_plan_invariants(W_indep, 12, 4, 4)
            assert inv_err is None, f"internal test bug: {inv_err}"

            b = Cell().double().eval()
            sign_configs = [
                (0.22, 0.31, 0.8, 0.8),
                (-0.44, 0.17, -0.8, 0.8),
                (0.39, -0.45, 0.8, -0.8),
                (-0.15, -0.28, -0.8, -0.8),
            ]
            max_exec = 0.0
            max_fd = 0.0
            max_perm = 0.0
            max_single = 0.0

            for cfg_idx, (cR, cA, gR, gA) in enumerate(sign_configs):
                # Mutate live weights on the SAME block instance to prove live parameter usage!
                wl.load_block_weights(b, wl.make_block_weights(rng, cR, cA, gR, gA))
                for B in (1, 2, 3, 5):
                    # Noncentered states with variance > 1
                    r_in = torch.from_numpy(rng.normal(0.75, 1.6, size=(B, 12)))
                    a_in = torch.from_numpy(rng.normal(-0.65, 1.7, size=(B, 12)))
                    r_snap, a_snap, w_snap = r_in.clone(), a_in.clone(), W_indep.clone()
                    sd_snap = {k: v.clone() for k, v in b.state_dict().items()}

                    out = b.sparse(r_in, a_in, W_indep)
                    s_err = ref.check_sparse_outputs(out, (B, 12))
                    if s_err is not None:
                        raise ValueError(f"cfg={cfg_idx}, B={B}: {s_err}")
                    if not (torch.equal(r_in, r_snap) and torch.equal(a_in, a_snap) and torch.equal(W_indep, w_snap)):
                        raise ValueError("sparse mutated inputs")
                    for k, v in b.state_dict().items():
                        if not torch.equal(v, sd_snap[k]):
                            raise ValueError(f"sparse mutated parameter {k}")

                    ref_out = ref.ref_sparse_step(r_in, a_in, W_indep, cR, cA, gR, gA)
                    err = max(float((c - r).abs().max().item()) for c, r in zip(out, ref_out))
                    max_exec = max(max_exec, err)

                    # Central FD check on B=3 for all 4 sign configs
                    if B == 3:
                        fd_dr, fd_da = ref.ref_sparse_fd_diagonals(r_in, a_in, W_indep, cR, cA, gR, gA, h=1e-6)
                        fd_err = max(
                            float((out[2] - fd_dr).abs().max().item()),
                            float((out[3] - fd_da).abs().max().item()),
                        )
                        max_fd = max(max_fd, fd_err)

                    # Batch permutation & single-row consistency on B=5
                    if B == 5:
                        perm = torch.tensor([3, 0, 4, 1, 2], dtype=torch.int64)
                        out_perm = b.sparse(r_in[perm], a_in[perm], W_indep)
                        p_err = max(float((op - o[perm]).abs().max().item()) for op, o in zip(out_perm, out))
                        max_perm = max(max_perm, p_err)
                        for row_i in range(B):
                            out_1 = b.sparse(r_in[row_i : row_i + 1], a_in[row_i : row_i + 1], W_indep)
                            sr_err = max(float((o1[0] - o[row_i]).abs().max().item()) for o1, o in zip(out_1, out))
                            max_single = max(max_single, sr_err)

            add_case("sparse_live_weights_and_batches", max_exec <= 1e-8, f"max_exec={max_exec:.2e}")
            add_case("sparse_central_fd_diagonals", max_fd <= 1e-7, f"max_fd={max_fd:.2e}")
            add_case(
                "sparse_batch_perm_and_single_row",
                max_perm <= 1e-12 and max_single <= 1e-12,
                f"max_perm={max_perm:.2e}, max_single={max_single:.2e}",
            )
        except Exception as exc:
            add_case("sparse_execution_probes", False, str(exc))

    # 3. Calibration contract check (shape, dtype, finiteness, no mutation, isolation across cells)
    with torch.no_grad():
        try:
            panel0 = wl.PanelResources(wl.PANEL_SPECS[0], backbone.Decoder)
            c0 = wl.generate_cell(panel0, 0)
            c1 = wl.generate_cell(panel0, 1)

            def call_cal(cell_dict):
                p = Profile()
                if not hasattr(p, "calibrate"):
                    return torch.zeros_like(cell_dict["monitors"])
                h, m, s = cell_dict["history"].clone(), cell_dict["monitors"].clone(), cell_dict["sd"].clone()
                h0, m0, s0 = h.clone(), m.clone(), s.clone()
                out = p.calibrate(h, m, s)
                if not (torch.equal(h, h0) and torch.equal(m, m0) and torch.equal(s, s0)):
                    raise ValueError("calibrate mutated inputs")
                if (
                    not isinstance(out, torch.Tensor)
                    or out.device.type != "cpu"
                    or out.dtype != torch.float64
                    or tuple(out.shape) != (2, 2, 24)
                    or not bool(torch.isfinite(out).all().item())
                ):
                    raise ValueError("calibrate returned invalid tensor")
                return out

            cal0_a = call_cal(c0)
            _ = call_cal(c1)
            cal0_b = call_cal(c0)
            iso_ok = bool(torch.equal(cal0_a, cal0_b))
            add_case("calibrate_contract_and_isolation", iso_ok, f"exact_match={iso_ok}")
        except Exception as exc:
            add_case("calibrate_contract_and_isolation", False, str(exc))

    return cases


def _worker_main(worker_id: int, assignments: list[tuple[int, int]], repro_pairs: list[tuple[int, int]], out_q):
    """Worker process: 1 Torch thread, torch.no_grad, evaluates assigned cells + repro probes."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["TORCH_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    child_rss_before = _child_rss_kib()
    try:
        backbone, cell_mod, diff_mod = _import_candidate()
        Profile = diff_mod.Profile
        Cell = cell_mod.Cell

        panel_cache: dict[int, wl.PanelResources] = {}

        def get_panel(p_idx: int) -> wl.PanelResources:
            if p_idx not in panel_cache:
                panel_cache[p_idx] = wl.PanelResources(wl.PANEL_SPECS[p_idx], backbone.Decoder)
            return panel_cache[p_idx]

        # 1. Cross-worker & cross-instance exact reproducibility probes
        repro_results = {}
        with torch.no_grad():
            for p_idx, cell_idx in repro_pairs:
                panel = get_panel(p_idx)
                cell_data = wl.generate_cell(panel, cell_idx)
                spec = panel.spec
                runs = []
                for _ in range(2):
                    prof = Profile()
                    blk = Cell().double().eval()
                    wl.load_block_weights(blk, panel.block_state)
                    if hasattr(prof, "calibrate"):
                        off = prof.calibrate(
                            cell_data["history"].clone(),
                            cell_data["monitors"].clone(),
                            cell_data["sd"].clone(),
                        )
                    else:
                        off = torch.zeros_like(cell_data["monitors"])
                    S_hat, P_hat = off[0], off[1]
                    z_corr_R = cell_data["Z_R"] + cell_data["S_true"][0] + cell_data["P_true"][0] - (S_hat[0] + P_hat[0])
                    z_corr_A = cell_data["Z_A"] + cell_data["S_true"][1] + cell_data["P_true"][1] - (S_hat[1] + P_hat[1])
                    X_R = ref.ref_path(z_corr_R, cell_data["noise_R"], panel.steps)
                    X_A = ref.ref_path(z_corr_A, cell_data["noise_A"], panel.steps)
                    W = prof.plan(blk, X_R.clone(), X_A.clone(), wl.DEGREE)
                    sp = blk.sparse(X_R[:3].clone(), X_A[:3].clone(), W.clone())
                    runs.append((off, W, sp))
                inst_exact = (
                    torch.equal(runs[0][0], runs[1][0])
                    and torch.equal(runs[0][1], runs[1][1])
                    and all(torch.equal(a, b) for a, b in zip(runs[0][2], runs[1][2]))
                )
                # Hash exact bytes for compact cross-worker comparison
                import hashlib
                h = hashlib.sha256()
                h.update(runs[0][0].contiguous().numpy().tobytes())
                h.update(runs[0][1].contiguous().numpy().tobytes())
                for t in runs[0][2]:
                    h.update(t.contiguous().numpy().tobytes())
                repro_results[(p_idx, cell_idx)] = {
                    "inst_exact": bool(inst_exact),
                    "digest": h.hexdigest(),
                }

        # 2. Evaluate all assigned fidelity cells
        metrics_by_regime: dict[str, list[dict[str, float]]] = {r: [] for r in wl.REGIME_NAMES}
        max_exec_err = 0.0
        n_done = 0

        with torch.no_grad():
            for p_idx, cell_idx in assignments:
                panel = get_panel(p_idx)
                spec = panel.spec
                cd = wl.generate_cell(panel, cell_idx)

                prof = Profile()
                blk = Cell().double().eval()
                wl.load_block_weights(blk, panel.block_state)

                # Step 1: Calibrate
                h_in = cd["history"].clone()
                m_in = cd["monitors"].clone()
                s_in = cd["sd"].clone()
                check_mut = (cell_idx % 20 == 0)
                if check_mut:
                    h_snap, m_snap, s_snap = h_in.clone(), m_in.clone(), s_in.clone()
                if hasattr(prof, "calibrate"):
                    off = prof.calibrate(h_in, m_in, s_in)
                else:
                    off = torch.zeros_like(m_in)
                if check_mut and not (torch.equal(h_in, h_snap) and torch.equal(m_in, m_snap) and torch.equal(s_in, s_snap)):
                    raise ValueError(f"{spec.panel_id}[{cell_idx}]: calibrate mutated inputs")
                if (
                    not isinstance(off, torch.Tensor)
                    or off.device.type != "cpu"
                    or off.dtype != torch.float64
                    or tuple(off.shape) != (2, 2, wl.N_FEAT)
                    or not bool(torch.isfinite(off).all().item())
                ):
                    raise ValueError(f"{spec.panel_id}[{cell_idx}]: invalid calibrate output")

                S_hat, P_hat = off[0], off[1]
                Z_meas_R = cd["Z_R"] + cd["S_true"][0] + cd["P_true"][0]
                Z_meas_A = cd["Z_A"] + cd["S_true"][1] + cd["P_true"][1]
                Z_corr_R = Z_meas_R - (S_hat[0] + P_hat[0])
                Z_corr_A = Z_meas_A - (S_hat[1] + P_hat[1])

                X_R_s = ref.ref_path(Z_corr_R, cd["noise_R"], panel.steps)
                X_A_s = ref.ref_path(Z_corr_A, cd["noise_A"], panel.steps)
                if not (bool(torch.isfinite(X_R_s).all().item()) and bool(torch.isfinite(X_A_s).all().item())):
                    raise ValueError(f"{spec.panel_id}[{cell_idx}]: nonfinite corrected paths")

                X_R_d = ref.ref_path(cd["Z_R"], cd["noise_R"], panel.steps)
                X_A_d = ref.ref_path(cd["Z_A"], cd["noise_A"], panel.steps)

                # Step 2: Plan
                xr_in, xa_in = X_R_s.clone(), X_A_s.clone()
                if check_mut:
                    xr_snap, xa_snap = xr_in.clone(), xa_in.clone()
                    sd_snap = {k: v.clone() for k, v in blk.state_dict().items()}
                W = prof.plan(blk, xr_in, xa_in, wl.DEGREE)
                inv_err = ref.check_plan_invariants(W, wl.N_FEAT, wl.DEGREE, min_inc=4)
                if inv_err is not None:
                    raise ValueError(f"{spec.panel_id}[{cell_idx}]: {inv_err}")
                if check_mut:
                    if not (torch.equal(xr_in, xr_snap) and torch.equal(xa_in, xa_snap)):
                        raise ValueError(f"{spec.panel_id}[{cell_idx}]: plan mutated inputs")
                    for k, v in blk.state_dict().items():
                        if not torch.equal(v, sd_snap[k]):
                            raise ValueError(f"{spec.panel_id}[{cell_idx}]: plan mutated parameter {k}")

                # Step 3: Replay sparse & dense
                cR, cA, gR, gA = spec.cR, spec.cA, spec.gR, spec.gA
                YR_s, YA_s, DR_s, DA_s, exec_err = ref.run_candidate_sparse_replay(
                    blk, X_R_s, X_A_s, W, cR, cA, gR, gA, check_mutation=check_mut
                )
                if exec_err > max_exec_err:
                    max_exec_err = exec_err
                YR_d, YA_d, DR_d, DA_d = ref.run_dense_replay(X_R_d, X_A_d, cR, cA, gR, gA)

                # Step 4: Score
                m = ref.compute_cell_fidelity(
                    cd["S_true"], cd["P_true"], S_hat, P_hat,
                    YR_s, YA_s, DR_s, DA_s,
                    YR_d, YA_d, DR_d, DA_d,
                    cR, cA, panel.decoder, cd["s_obs"],
                )
                metrics_by_regime[spec.regime_id].append(m)
                n_done += 1

        child_rss_after = _child_rss_kib()
        cuda_used = bool(torch.cuda.is_initialized())
        out_q.put({
            "ok": True,
            "worker_id": worker_id,
            "n_done": n_done,
            "max_exec_err": max_exec_err,
            "repro": repro_results,
            "metrics_by_regime": metrics_by_regime,
            "peak_rss_mib": _peak_rss_mib(),
            "spawned_children": child_rss_after > child_rss_before,
            "cuda_used": cuda_used,
        })
    except Exception as exc:
        out_q.put({
            "ok": False,
            "worker_id": worker_id,
            "error": f"{exc}\n{traceback.format_exc()}",
            "peak_rss_mib": _peak_rss_mib(),
            "spawned_children": _child_rss_kib() > child_rss_before,
            "cuda_used": bool(torch.cuda.is_initialized()),
        })


def main() -> int:
    t0 = time.monotonic()
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    torch.set_num_threads(1)

    all_cases: list[dict[str, Any]] = []
    families_summary: dict[str, Any] = {}

    # Phase 1: Integrity & boundary checks
    c_int = _run_integrity_and_boundary_checks()
    all_cases.extend(c_int)
    int_ok = all(c["passed"] for c in c_int)

    # Phase 2: Planning & execution isolated probes (skip only if module import / inheritance failed)
    can_run_probes = any(c["name"] == "class_inheritance" and c["passed"] for c in c_int)
    if can_run_probes:
        c_probe = _run_planning_and_execution_probes()
        all_cases.extend(c_probe)
    else:
        c_probe = []
        all_cases.append({
            "family": "planning_and_execution_probes",
            "name": "skipped_due_to_import_or_inheritance_failure",
            "passed": False,
            "detail": "class_inheritance failed",
        })

    # Phase 3: Concurrent 2-worker fidelity evaluation across 6 regimes x 2 panels x 80 cells = 960 cells
    repro_pairs = [(0, 3), (5, 7), (10, 11)]
    worker_tasks: list[list[tuple[int, int]]] = [[], []]
    for p_idx in range(len(wl.PANEL_SPECS)):
        for cell_idx in range(wl.CELLS_PER_PANEL):
            worker_tasks[(p_idx * wl.CELLS_PER_PANEL + cell_idx) % 2].append((p_idx, cell_idx))

    worker_results = []
    fidelity_error_detail = ""
    if can_run_probes:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = []
        for wid in range(2):
            p = ctx.Process(target=_worker_main, args=(wid, worker_tasks[wid], repro_pairs, q))
            p.start()
            procs.append(p)
        for _ in range(2):
            worker_results.append(q.get())
        for p in procs:
            p.join()
        worker_results.sort(key=lambda d: d["worker_id"])

        workers_ok = all(r.get("ok", False) for r in worker_results)
        if not workers_ok:
            errs = [r.get("error", "unknown") for r in worker_results if not r.get("ok", False)]
            fidelity_error_detail = " | ".join(errs)
    else:
        workers_ok = False
        fidelity_error_detail = "skipped due to import/inheritance failure"

    # Reproducibility across instances and workers
    if workers_ok:
        r0, r1 = worker_results[0]["repro"], worker_results[1]["repro"]
        repro_ok = True
        repro_msgs = []
        for pair in repro_pairs:
            a, b = r0[pair], r1[pair]
            if not (a["inst_exact"] and b["inst_exact"] and a["digest"] == b["digest"]):
                repro_ok = False
                repro_msgs.append(f"mismatch on {pair}: {a} vs {b}")
        all_cases.append({
            "family": "planning_and_execution_probes",
            "name": "exact_reproducibility_across_instances_and_workers",
            "passed": repro_ok,
            "detail": "exact match across 2 workers x 2 instances" if repro_ok else "; ".join(repro_msgs),
        })
    else:
        all_cases.append({
            "family": "planning_and_execution_probes",
            "name": "exact_reproducibility_across_instances_and_workers",
            "passed": False,
            "detail": fidelity_error_detail[:400],
        })

    # Resource & discipline checks
    parent_rss = _peak_rss_mib()
    worker_rss_list = [r.get("peak_rss_mib", 0.0) for r in worker_results] if worker_results else [0.0]
    max_worker_rss = max(worker_rss_list)
    total_mem_mib = parent_rss + 2.0 * max_worker_rss
    mem_ok = total_mem_mib < MEM_LIMIT_MIB
    no_children = not any(r.get("spawned_children", False) for r in worker_results)
    no_gpu = not any(r.get("cuda_used", False) for r in worker_results) and not bool(torch.cuda.is_initialized())
    all_cases.append({
        "family": "resource_and_discipline",
        "name": "memory_budget_under_2048_mib",
        "passed": mem_ok,
        "detail": f"parent={parent_rss:.1f}MiB, max_worker={max_worker_rss:.1f}MiB, formula={total_mem_mib:.1f}MiB < {MEM_LIMIT_MIB}",
    })
    all_cases.append({
        "family": "resource_and_discipline",
        "name": "no_extra_processes_or_gpu",
        "passed": no_children and no_gpu,
        "detail": f"no_children={no_children}, no_gpu={no_gpu}",
    })

    # Aggregate 6 regimes & check ceilings
    regime_means: dict[str, dict[str, float]] = {}
    pooled_vals: dict[str, float] = {}
    worst_vals: dict[str, float] = {}
    max_exec_err = 0.0

    if workers_ok:
        max_exec_err = max(r["max_exec_err"] for r in worker_results)
        merged: dict[str, list[dict[str, float]]] = {r: [] for r in wl.REGIME_NAMES}
        for wr in worker_results:
            for rname, lst in wr["metrics_by_regime"].items():
                merged[rname].extend(lst)

        for rname in wl.REGIME_NAMES:
            rows = merged[rname]
            assert len(rows) == 2 * wl.CELLS_PER_PANEL, f"expected 160 cells in {rname}, got {len(rows)}"
            rmeans = {}
            for mkey in ref.CEILINGS:
                rmeans[mkey] = float(np.mean([row[mkey] for row in rows]))
            regime_means[rname] = rmeans

            # Record per-regime worst-ceiling status as a case per regime
            reg_fails = []
            for mkey, (_, worst_ceil) in ref.CEILINGS.items():
                if rmeans[mkey] > worst_ceil:
                    reg_fails.append(f"{mkey}={rmeans[mkey]:.6f}>{worst_ceil}")
            all_cases.append({
                "family": rname,
                "name": f"{rname}_within_worst_ceilings",
                "passed": len(reg_fails) == 0,
                "detail": "all 6 measures <= worst ceiling" if not reg_fails else ", ".join(reg_fails),
                "metrics": rmeans,
            })

        for mkey, (pool_ceil, worst_ceil) in ref.CEILINGS.items():
            vals = [regime_means[rname][mkey] for rname in wl.REGIME_NAMES]
            pooled_vals[mkey] = float(np.mean(vals))
            worst_vals[mkey] = float(np.max(vals))
            all_cases.append({
                "family": "fidelity_ceilings",
                "name": f"pooled_{mkey}",
                "passed": pooled_vals[mkey] <= pool_ceil,
                "detail": f"value={pooled_vals[mkey]:.6f}, ceiling={pool_ceil}",
            })
            all_cases.append({
                "family": "fidelity_ceilings",
                "name": f"worst_{mkey}",
                "passed": worst_vals[mkey] <= worst_ceil,
                "detail": f"value={worst_vals[mkey]:.6f}, ceiling={worst_ceil}",
            })
    else:
        for rname in wl.REGIME_NAMES:
            all_cases.append({
                "family": rname,
                "name": f"{rname}_execution",
                "passed": False,
                "detail": fidelity_error_detail[:400],
            })
        for mkey, (pool_ceil, worst_ceil) in ref.CEILINGS.items():
            all_cases.append({
                "family": "fidelity_ceilings",
                "name": f"pooled_{mkey}",
                "passed": False,
                "detail": "worker execution failed",
            })
            all_cases.append({
                "family": "fidelity_ceilings",
                "name": f"worst_{mkey}",
                "passed": False,
                "detail": "worker execution failed",
            })

    # Summarize families
    fam_names = []
    for c in all_cases:
        if c["family"] not in fam_names:
            fam_names.append(c["family"])
    for fname in fam_names:
        fc = [c for c in all_cases if c["family"] == fname]
        fp = sum(1 for c in fc if c["passed"])
        families_summary[fname] = {
            "total": len(fc),
            "pass": fp,
            "fail": len(fc) - fp,
            "passed": fp == len(fc),
        }

    total = len(all_cases)
    n_pass = sum(1 for c in all_cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (n_fail == 0 and total > 0) else 0.0
    elapsed = time.monotonic() - t0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "memory": {
            "parent_peak_rss_mib": round(parent_rss, 2),
            "max_worker_peak_rss_mib": round(max_worker_rss, 2),
            "combined_mib": round(total_mem_mib, 2),
            "limit_mib": MEM_LIMIT_MIB,
        },
        "max_sparse_exec_err": max_exec_err,
        "pooled": pooled_vals,
        "worst": worst_vals,
        "ceilings": {k: {"pooled": v[0], "worst": v[1]} for k, v in ref.CEILINGS.items()},
        "regimes": regime_means,
        "families": families_summary,
        "cases": all_cases,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    with open(REWARD_PATH, "w", encoding="utf-8") as f:
        f.write(f"{reward}\n")

    print(
        f"Verifier finished in {elapsed:.2f}s | pass={n_pass}/{total} | "
        f"mem={total_mem_mib:.1f}MiB | reward={reward}"
    )
    if pooled_vals:
        for k, (pc, wc) in ref.CEILINGS.items():
            pv, wv = pooled_vals[k], worst_vals[k]
            ph = (pc - pv) / pc * 100.0
            wh = (wc - wv) / wc * 100.0
            print(f"  {k:22s}: pooled={pv:.6f}/{pc:.5f} ({ph:+.1f}%) | worst={wv:.6f}/{wc:.5f} ({wh:+.1f}%)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
        err_payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"verifier_fatal": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
            "cases": [{"family": "verifier_fatal", "name": "unhandled_exception", "passed": False, "detail": f"{exc}\n{traceback.format_exc()}"}],
        }
        with open(RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(err_payload, f, indent=2)
        with open(REWARD_PATH, "w", encoding="utf-8") as f:
            f.write("0.0\n")
        print(f"Verifier caught fatal error: {exc}", file=sys.stderr)
        sys.exit(0)
