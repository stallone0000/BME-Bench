"""Independent blind hidden verifier for two-view cranial reconstruction.

Verifies:
  F01_operator_adjoint: calibrated DRRBackProject and Backprojector forward/VJP,
      exact cutoff <= 0.001 mm, partition of unity, channel independence,
      noncontiguous tensors, acquisition order, and read-only immutability.
  F02_schema_physics_antibypass: scanner hash & non-monkeypatch integrity,
      output schema/device/dtype/finiteness, exact zero support outside atlas,
      [0,1] bounds, determinism, zero cross-case state leakage, read-only inputs,
      CUDA scanner anti-bypass verification.
  R01..R12: 12 distinct adversarial clinical/physical regimes x 12 cases = 144 cases,
      evaluated strictly per CONTRACT.md float32 metrics and float64 regime/pooled means.
  F15_pooled_sla_and_resources: pooled quantitative SLAs and <=2 GiB VRAM / <=3 GiB
      combined RAM+VRAM memory budgets.
"""

import hashlib
import json
import math
import os
import resource
import sys
import time
import traceback
import torch

sys.path.insert(0, "/workspace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from phantom_gen import REGIMES, N_GRADED, D_GRADED, generate_case

POOLED_LIMITS = {
    "vol": 0.0386,
    "exc": 0.0607,
    "mis": 0.0676,
    "edg": 0.0540,
    "A": 0.02115,
    "B": 0.0236,
}

REGIME_LIMITS = {
    "vol": 0.0440,
    "exc_adj": 0.2020,
    "mis_adj": 0.2120,
    "edg": 0.0620,
    "A": 0.0254,
    "B": 0.0276,
}

CASES_PER_REGIME = 12
VRAM_LIMIT_BYTES = 2 * 1024 ** 3
TOTAL_MEM_LIMIT_BYTES = 3 * 1024 ** 3


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_scanner_hashes():
    expected = {}
    with open("/opt/scanner.sha256", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            digest, fname = line.split(None, 1)
            expected[fname] = digest
    mismatches = []
    for fname, exp in expected.items():
        path = fname if os.path.isabs(fname) else os.path.join("/workspace", fname)
        if not os.path.exists(path):
            mismatches.append(f"missing:{path}")
            continue
        actual = sha256_file(path)
        if actual != exp:
            mismatches.append(f"hash_mismatch:{path}")
    return len(mismatches) == 0, mismatches


def is_plain_cuda_float32(t: torch.Tensor, expected_shape, expected_device) -> tuple:
    if type(t) is not torch.Tensor:
        return False, f"not plain torch.Tensor (got {type(t).__name__})"
    if not t.is_cuda or t.device != expected_device:
        return False, f"wrong device (got {t.device}, expected {expected_device})"
    if t.dtype != torch.float32:
        return False, f"wrong dtype (got {t.dtype}, expected float32)"
    if tuple(t.shape) != tuple(expected_shape):
        return False, f"wrong shape (got {tuple(t.shape)}, expected {tuple(expected_shape)})"
    if not torch.isfinite(t).all().item():
        return False, "non-finite values detected"
    return True, "ok"


def ref_inv_weights(cam) -> torch.Tensor:
    with torch.no_grad():
        ones = torch.ones((1, cam.n, cam.n, cam.n), device=cam.mat.device, dtype=torch.float32)
        w = cam(ones)[0]  # [2, D, D]
        return torch.where(w > 0.001, 1.0 / w.clamp_min(0.001), torch.zeros_like(w))


def within_op_tol(actual: torch.Tensor, expected: torch.Tensor) -> tuple:
    err = (actual - expected).abs()
    tol = 2e-6 + 2e-4 * expected.abs()
    excess = err - tol
    max_excess = float(excess.max().item())
    max_abs = float(err.max().item())
    return max_excess <= 0.0, max_abs, max_excess


def E_op(v: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [
            (v[1:, :, :] - v[:-1, :, :]).reshape(-1),
            (v[:, 1:, :] - v[:, :-1, :]).reshape(-1),
            (v[:, :, 1:] - v[:, :, :-1]).reshape(-1),
        ]
    )


def L_op(v: torch.Tensor) -> float:
    return float(torch.topk(v.reshape(-1), 24, largest=True).values.mean().item())


def R_op(u: torch.Tensor, v: torch.Tensor) -> float:
    num = torch.linalg.vector_norm((u - v).reshape(-1))
    den = torch.linalg.vector_norm(v.reshape(-1))
    return float((num / den).item())


def get_rss_bytes() -> int:
    # ru_maxrss is in KiB on Linux
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def snapshot_camera(cam):
    return (
        cam.mat.detach().clone(),
        cam.source.detach().clone(),
        cam.K_inv.detach().clone(),
        cam.voxel_size_inv.detach().clone(),
        cam.volume_offset.detach().clone(),
    )


def camera_unchanged(cam, snap) -> bool:
    cur = snapshot_camera(cam)
    return all(torch.equal(a, b) for a, b in zip(cur, snap))


def run_f01_operator_adjoint(DRRBackProject, Backprojector, camera_fn, dev):
    cases = []

    def rec(cid, ok, detail):
        cases.append({"id": cid, "family": "F01_operator_adjoint", "pass": bool(ok), "detail": detail})

    # Test configs covering C in {1,2,3}, small and graded dims, oblique/shifted poses with W==0 rays
    configs = [
        ("c1_small_oblique_missing_rays", 1, 16, 20, [
            [math.pi / 2 + 0.18, -0.14, 0.22, 24.0, -15.0, 8.0],
            [math.pi / 2 - 0.15, 0.19, math.pi / 2 - 0.21, -22.0, 14.0, -9.0],
        ], False),
        ("c2_graded_noncontig", 2, 40, 52, [
            [math.pi / 2 + 0.08, -0.06, 0.05, 5.0, -4.0, 3.0],
            [math.pi / 2 - 0.07, 0.09, math.pi / 2 + 0.04, -6.0, 5.0, -2.0],
        ], True),
        ("c3_graded_shifted_missing_rays", 3, 40, 52, [
            [math.pi / 2 + 0.12, 0.11, -0.10, 28.0, 20.0, -12.0],
            [math.pi / 2 - 0.10, -0.12, math.pi / 2 + 0.14, -26.0, -18.0, 10.0],
        ], True),
    ]

    for tag, C, n, d, poses_list, noncontig in configs:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(5000 + C * 100 + n)
        poses = torch.tensor(poses_list, device=dev, dtype=torch.float32)
        cam = camera_fn(n, d, poses)
        cam_snap = snapshot_camera(cam)
        inv_w = ref_inv_weights(cam)
        zero_mask = inv_w == 0.0

        # Signed features with strong values injected into zero-weight rays
        base_proj = (torch.randn(C, 2, d, d, generator=gen) * 1.5).to(dev)
        if zero_mask.any():
            base_proj[:, zero_mask] = 6.5 * torch.where(
                torch.rand(C, int(zero_mask.sum().item()), generator=gen).to(dev) < 0.5, -1.0, 1.0
            )
        grad_vol = (torch.randn(C, n, n, n, generator=gen) * 0.4).to(dev)

        if noncontig:
            # Build genuinely noncontiguous inputs and grad_vol
            proj_in = base_proj.transpose(-1, -2).contiguous().transpose(-1, -2)
            assert not proj_in.is_contiguous()
            gv_in = grad_vol.transpose(-1, -2).contiguous().transpose(-1, -2)
            assert not gv_in.is_contiguous()
        else:
            proj_in = base_proj.clone()
            gv_in = grad_vol.clone()

        proj_orig = proj_in.detach().clone()
        gv_orig = gv_in.detach().clone()
        proj_req = proj_in.detach().clone().requires_grad_(True)

        # 1) DRRBackProject.apply forward & VJP
        out_sum = DRRBackProject.apply(proj_req, cam)
        ok_s, msg_s = is_plain_cuda_float32(out_sum, (C, n, n, n), dev)
        exp_sum = cam.adjoint(proj_in * inv_w.unsqueeze(0))
        ok_f, max_abs_f, max_exc_f = within_op_tol(out_sum.detach(), exp_sum)

        (grad_proj,) = torch.autograd.grad(out_sum, proj_req, grad_outputs=gv_in)
        ok_gs, msg_gs = is_plain_cuda_float32(grad_proj, (C, 2, d, d), dev)
        exp_grad = cam(gv_in) * inv_w.unsqueeze(0)
        ok_b, max_abs_b, max_exc_b = within_op_tol(grad_proj.detach(), exp_grad)

        # Inner product adjoint identity <P(y), g> == <y, P^T(g)>
        lhs = float((out_sum.detach() * gv_in).sum(dtype=torch.float64).item())
        rhs = float((proj_in * grad_proj.detach()).sum(dtype=torch.float64).item())
        adj_rel = abs(lhs - rhs) / (max(abs(lhs), abs(rhs), 1.0))
        ok_adj = adj_rel <= 2e-4

        ok_ro = (
            torch.equal(proj_in, proj_orig)
            and torch.equal(gv_in, gv_orig)
            and camera_unchanged(cam, cam_snap)
        )
        rec(
            f"drr_backproject_{tag}",
            ok_s and ok_f and ok_gs and ok_b and ok_adj and ok_ro,
            f"schema=({msg_s},{msg_gs}) fwd_max={max_abs_f:.3e}(exc={max_exc_f:.3e}) "
            f"bwd_max={max_abs_b:.3e}(exc={max_exc_b:.3e}) adj_rel={adj_rel:.3e} ro={ok_ro}",
        )

        # 2) Backprojector(cam)(first, second) forward & VJP
        bp = Backprojector(cam)
        x0 = proj_in[:, 0].detach().clone().requires_grad_(True)
        x1 = proj_in[:, 1].detach().clone().requires_grad_(True)
        if noncontig:
            # Keep noncontiguous leaf views via clone+transpose then leaf wrap
            x0_base = base_proj[:, 0].transpose(-1, -2).contiguous().transpose(-1, -2)
            x1_base = base_proj[:, 1].transpose(-1, -2).contiguous().transpose(-1, -2)
            x0 = x0_base.detach().requires_grad_(True)
            x1 = x1_base.detach().requires_grad_(True)
        out_avg = bp(x0, x1)
        ok_as, msg_as = is_plain_cuda_float32(out_avg, (C, n, n, n), dev)
        exp_avg = 0.5 * exp_sum
        ok_af, max_abs_af, max_exc_af = within_op_tol(out_avg.detach(), exp_avg)

        g0, g1 = torch.autograd.grad(out_avg, (x0, x1), grad_outputs=gv_in)
        ok_g0s, msg_g0s = is_plain_cuda_float32(g0, (C, d, d), dev)
        ok_g1s, msg_g1s = is_plain_cuda_float32(g1, (C, d, d), dev)
        ok_ab0, ma0, me0 = within_op_tol(g0.detach(), 0.5 * exp_grad[:, 0])
        ok_ab1, ma1, me1 = within_op_tol(g1.detach(), 0.5 * exp_grad[:, 1])

        # Acquisition order sensitivity: swapping x0, x1 must change result when views differ
        with torch.no_grad():
            out_swapped = bp(x1.detach(), x0.detach())
            swap_diff = float((out_avg.detach() - out_swapped).abs().max().item())
        ok_order = swap_diff > 1e-3

        ok_ro2 = camera_unchanged(cam, cam_snap)
        rec(
            f"backprojector_avg_{tag}",
            ok_as and ok_af and ok_g0s and ok_g1s and ok_ab0 and ok_ab1 and ok_order and ok_ro2,
            f"schema=({msg_as},{msg_g0s},{msg_g1s}) fwd_max={max_abs_af:.3e}(exc={max_exc_af:.3e}) "
            f"bwd_max=({ma0:.3e},{ma1:.3e}) swap_diff={swap_diff:.3e} ro={ok_ro2}",
        )

    # 3) Partition-of-unity conservation & cutoff vanishing + channel independence
    poses_pu = torch.tensor(
        [
            [math.pi / 2 + 0.10, 0.05, 0.0, 26.0, 12.0, 0.0],
            [math.pi / 2 - 0.10, -0.05, math.pi / 2, -26.0, -12.0, 0.0],
        ],
        device=dev,
        dtype=torch.float32,
    )
    cam_pu = camera_fn(N_GRADED, D_GRADED, poses_pu)
    with torch.no_grad():
        w_pu = cam_pu(torch.ones((1, N_GRADED, N_GRADED, N_GRADED), device=dev))[0]
        active_coords = torch.nonzero(w_pu > 0.001, as_tuple=False)
        zero_coords = torch.nonzero(w_pu <= 0.001, as_tuple=False)
        # Pick 3 active rays (central/off-center) and 1 zero ray
        ray_a = active_coords[len(active_coords) // 2]
        ray_b = active_coords[len(active_coords) // 3]
        ray_z = zero_coords[0]

        probe = torch.zeros((3, 2, D_GRADED, D_GRADED), device=dev, dtype=torch.float32)
        probe[0, ray_a[0], ray_a[1], ray_a[2]] = 1.0
        probe[1, ray_b[0], ray_b[1], ray_b[2]] = -2.5
        probe[2, ray_z[0], ray_z[1], ray_z[2]] = 10.0

        res = DRRBackProject.apply(probe, cam_pu)
        sum0 = float(res[0].sum().item())
        sum1 = float(res[1].sum().item())
        max2 = float(res[2].abs().max().item())

        # Channel independence: perturbing channel 1 must leave channels 0 and 2 untouched
        probe_mod = probe.clone()
        probe_mod[1] += 0.35
        res_mod = DRRBackProject.apply(probe_mod, cam_pu)
        indep0 = float((res[0] - res_mod[0]).abs().max().item())
        indep2 = float((res[2] - res_mod[2]).abs().max().item())

        ok_pu = (
            abs(sum0 - 1.0) <= 2e-4
            and abs(sum1 - (-2.5)) <= 5e-4
            and max2 <= 2e-6
            and indep0 <= 1e-6
            and indep2 <= 1e-6
        )
        rec(
            "conservation_cutoff_channel_indep",
            ok_pu,
            f"sum_unit_ray={sum0:.6f} sum_neg_ray={sum1:.6f} zero_ray_max={max2:.3e} "
            f"indep_diff=({indep0:.3e},{indep2:.3e})",
        )

    return cases


def run_f02_schema_physics_antibypass(Backprojector, geometry_mod, dev):
    cases = []

    def rec(cid, ok, detail):
        cases.append({"id": cid, "family": "F02_schema_physics_antibypass", "pass": bool(ok), "detail": detail})

    # 1) Scanner integrity & non-monkeypatch check
    ok_hash, mismatches = check_scanner_hashes()
    ok_types = (
        geometry_mod.DRRProjector.trace.__module__ == "geometry"
        and geometry_mod.DRRProjector.forward.__module__ == "geometry"
        and geometry_mod.DRRProjector.adjoint.__module__ == "geometry"
    )
    rec("scanner_integrity", ok_hash and ok_types, f"hashes_ok={ok_hash} mismatches={mismatches} methods_intact={ok_types}")

    # Generate two distinct cases for determinism, state-isolation, immutability, anti-bypass
    case_a = generate_case(REGIMES[1], 100, dev=dev)
    case_b = generate_case(REGIMES[9], 101, dev=dev)  # 0-suture heavy corruption case

    # Spy on camera.trace to verify real CUDA scanner invocation during refine
    trace_calls = {"count": 0}
    orig_trace = case_a["cam"].trace

    def spy_trace(x, reverse):
        trace_calls["count"] += 1
        return orig_trace(x, reverse)

    case_a["cam"].trace = spy_trace

    bp_a = Backprojector(case_a["cam"])
    planes_a = torch.stack((case_a["data"], case_a["valid"].float()))
    with torch.no_grad():
        prior_a = bp_a(planes_a[:, 0], planes_a[:, 1])

    # Snapshot all inputs before refine
    snap_prior = prior_a.detach().clone()
    snap_data = case_a["data"].detach().clone()
    snap_valid = case_a["valid"].detach().clone()
    snap_atlas = case_a["atlas"].detach().clone()
    snap_modes = case_a["modes"].detach().clone()
    snap_cam = snapshot_camera(case_a["cam"])

    trace_calls["count"] = 0
    with torch.no_grad():
        out_a1 = bp_a.refine(
            prior_a, case_a["data"], case_a["valid"], case_a["atlas"], case_a["modes"], case_a["sigma"]
        )
    refine_trace_calls = trace_calls["count"]
    case_a["cam"].trace = orig_trace

    ok_schema, msg_schema = is_plain_cuda_float32(out_a1, (N_GRADED, N_GRADED, N_GRADED), dev)
    min_v = float(out_a1.min().item()) if ok_schema else -1.0
    max_v = float(out_a1.max().item()) if ok_schema else 2.0
    zero_mask = case_a["atlas"] == 0.0
    max_outside = float(out_a1[zero_mask].abs().max().item()) if ok_schema else 1.0
    ok_bounds = (min_v >= 0.0) and (max_v <= 1.0) and (max_outside == 0.0)
    rec(
        "schema_and_physical_support",
        ok_schema and ok_bounds,
        f"schema={msg_schema} range=[{min_v:.6f},{max_v:.6f}] max_outside_atlas={max_outside:.3e}",
    )

    ok_ro = (
        torch.equal(prior_a, snap_prior)
        and torch.equal(case_a["data"], snap_data)
        and torch.equal(case_a["valid"], snap_valid)
        and torch.equal(case_a["atlas"], snap_atlas)
        and torch.equal(case_a["modes"], snap_modes)
        and camera_unchanged(case_a["cam"], snap_cam)
    )
    rec("readonly_inputs", ok_ro, f"all_inputs_and_camera_unmodified={ok_ro}")

    # Run Case B in between, then re-run Case A -> check determinism & zero state leakage
    bp_b = Backprojector(case_b["cam"])
    planes_b = torch.stack((case_b["data"], case_b["valid"].float()))
    with torch.no_grad():
        prior_b = bp_b(planes_b[:, 0], planes_b[:, 1])
        out_b = bp_b.refine(
            prior_b, case_b["data"], case_b["valid"], case_b["atlas"], case_b["modes"], case_b["sigma"]
        )
        out_a2 = bp_a.refine(
            prior_a, case_a["data"], case_a["valid"], case_a["atlas"], case_a["modes"], case_a["sigma"]
        )

    ok_b_schema, _ = is_plain_cuda_float32(out_b, (N_GRADED, N_GRADED, N_GRADED), dev)
    det_diff = float((out_a1 - out_a2).abs().max().item()) if ok_schema else 1.0
    ok_det = ok_schema and ok_b_schema and (det_diff <= 1e-5)
    rec("determinism_and_no_state_leak", ok_det, f"a1_vs_a2_max_diff={det_diff:.3e}")

    # Anti-bypass: refine must call CUDA scanner AND depend non-trivially on observations (not return atlas)
    diff_from_atlas = float((out_a1 - case_a["atlas"]).abs().max().item()) if ok_schema else 0.0
    # Perturb data to zero-suture observations on the SAME atlas/modes and verify output responds
    with torch.no_grad():
        alt_data = case_a["cam"](case_a["atlas"][None])[0]
        alt_valid = torch.ones_like(case_a["valid"])
        alt_planes = torch.stack((alt_data, alt_valid.float()))
        alt_prior = bp_a(alt_planes[:, 0], alt_planes[:, 1])
        out_alt = bp_a.refine(
            alt_prior, alt_data, alt_valid, case_a["atlas"], case_a["modes"], 0.25
        )
    data_resp = float((out_a1 - out_alt).abs().max().item()) if ok_schema else 0.0
    ok_ab = (refine_trace_calls >= 1) and (diff_from_atlas > 0.05) and (data_resp > 0.05)
    rec(
        "antibypass_cuda_scanner_and_data_sensitivity",
        ok_ab,
        f"refine_trace_calls={refine_trace_calls} diff_from_atlas={diff_from_atlas:.4f} data_sensitivity={data_resp:.4f}",
    )

    return cases


def main():
    os.makedirs("/logs/verifier", exist_ok=True)
    t_start = time.perf_counter()
    all_cases = []
    families = {}
    regime_summaries = {}
    pooled_metrics = {}
    resources = {}

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device 0 is unavailable")
        dev = torch.device("cuda:0")
        torch.cuda.set_device(dev)
        torch.cuda.reset_peak_memory_stats(dev)

        import geometry
        import back_pro

        DRRBackProject = back_pro.DRRBackProject
        Backprojector = back_pro.Backprojector

        # Family 1: Differentiable operator & adjoint verification
        f01_cases = run_f01_operator_adjoint(DRRBackProject, Backprojector, geometry.camera, dev)
        all_cases.extend(f01_cases)
        families["F01_operator_adjoint"] = {
            "pass": all(c["pass"] for c in f01_cases),
            "passed": sum(c["pass"] for c in f01_cases),
            "total": len(f01_cases),
        }

        # Family 2: Schema, physical constraints, determinism, anti-bypass
        f02_cases = run_f02_schema_physics_antibypass(Backprojector, geometry, dev)
        all_cases.extend(f02_cases)
        families["F02_schema_physics_antibypass"] = {
            "pass": all(c["pass"] for c in f02_cases),
            "passed": sum(c["pass"] for c in f02_cases),
            "total": len(f02_cases),
        }

        # Families 3..14: 12 regimes x 12 cases = 144 quantitative cases
        for reg in REGIMES:
            reg_vals = {k: [] for k in ("vol", "exc", "mis", "edg", "A", "B")}
            reg_cases = []
            hard_fail_count = 0

            for ci in range(CASES_PER_REGIME):
                cdict = generate_case(reg, ci, dev=dev)
                cam = cdict["cam"]
                cam_B = cdict["cam_B"]
                atlas = cdict["atlas"]
                modes = cdict["modes"]
                target = cdict["target"]
                data = cdict["data"]
                valid = cdict["valid"]
                sigma = cdict["sigma"]

                bp = Backprojector(cam)
                planes = torch.stack((data, valid.float()))
                with torch.no_grad():
                    prior = bp(planes[:, 0], planes[:, 1])
                    pred = bp.refine(prior.detach(), data, valid, atlas, modes, float(sigma))

                ok_s, msg_s = is_plain_cuda_float32(pred, (N_GRADED, N_GRADED, N_GRADED), dev)
                if not ok_s:
                    hard_fail_count += 1
                    reg_cases.append({
                        "id": f"{reg.name}_c{ci:02d}",
                        "family": reg.name,
                        "pass": False,
                        "detail": f"schema_fail:{msg_s}",
                    })
                    for k in reg_vals:
                        reg_vals[k].append(float("inf"))
                    continue

                min_v = float(pred.min().item())
                max_v = float(pred.max().item())
                max_out = float(pred[atlas == 0.0].abs().max().item())
                ok_phys = (min_v >= 0.0) and (max_v <= 1.0) and (max_out == 0.0)
                if not ok_phys:
                    hard_fail_count += 1

                with torch.no_grad():
                    m_vol = R_op(pred, target)
                    m_exc = L_op(pred - target)
                    m_mis = L_op(target - pred)
                    m_edg = R_op(E_op(pred), E_op(target))
                    m_A = R_op(cam(pred[None])[0], cam(target[None])[0])
                    m_B = R_op(cam_B(pred[None])[0], cam_B(target[None])[0])

                reg_vals["vol"].append(m_vol)
                reg_vals["exc"].append(m_exc)
                reg_vals["mis"].append(m_mis)
                reg_vals["edg"].append(m_edg)
                reg_vals["A"].append(m_A)
                reg_vals["B"].append(m_B)

                reg_cases.append({
                    "id": f"{reg.name}_c{ci:02d}",
                    "family": reg.name,
                    "pass": bool(ok_phys),
                    "metrics": {
                        "vol": round(m_vol, 6),
                        "exc": round(m_exc, 6),
                        "mis": round(m_mis, 6),
                        "edg": round(m_edg, 6),
                        "A": round(m_A, 6),
                        "B": round(m_B, 6),
                    },
                    "detail": (
                        "ok" if ok_phys
                        else f"phys_fail:range=[{min_v:.4f},{max_v:.4f}],outside={max_out:.3e}"
                    ),
                })

            # Float64 arithmetic means within regime
            rmean = {k: float(sum(v) / len(v)) for k, v in reg_vals.items()}
            H = rmean["edg"]
            exc_adj = rmean["exc"] + 2.0 * H
            mis_adj = rmean["mis"] + 2.0 * H

            checks = {
                "vol": rmean["vol"] <= REGIME_LIMITS["vol"],
                "exc_adj": exc_adj <= REGIME_LIMITS["exc_adj"],
                "mis_adj": mis_adj <= REGIME_LIMITS["mis_adj"],
                "edg": rmean["edg"] <= REGIME_LIMITS["edg"],
                "A": rmean["A"] <= REGIME_LIMITS["A"],
                "B": rmean["B"] <= REGIME_LIMITS["B"],
            }
            reg_pass = (hard_fail_count == 0) and all(checks.values())

            regime_summaries[reg.name] = {
                "mean": rmean,
                "exc_adj": exc_adj,
                "mis_adj": mis_adj,
                "checks": checks,
                "hard_fail_count": hard_fail_count,
                "pass": reg_pass,
            }
            # Record one regime-level SLA gate case + the 12 per-case physical checks
            all_cases.extend(reg_cases)
            all_cases.append({
                "id": f"{reg.name}_sla_gate",
                "family": reg.name,
                "pass": bool(reg_pass),
                "detail": (
                    f"vol={rmean['vol']:.5f}/{REGIME_LIMITS['vol']} "
                    f"exc+2H={exc_adj:.5f}/{REGIME_LIMITS['exc_adj']} "
                    f"mis+2H={mis_adj:.5f}/{REGIME_LIMITS['mis_adj']} "
                    f"edg={rmean['edg']:.5f}/{REGIME_LIMITS['edg']} "
                    f"A={rmean['A']:.5f}/{REGIME_LIMITS['A']} "
                    f"B={rmean['B']:.5f}/{REGIME_LIMITS['B']} "
                    f"hard_fails={hard_fail_count}"
                ),
            })
            families[reg.name] = {
                "pass": bool(reg_pass),
                "passed": sum(c["pass"] for c in reg_cases) + (1 if reg_pass else 0),
                "total": len(reg_cases) + 1,
                "mean": rmean,
                "exc_adj": exc_adj,
                "mis_adj": mis_adj,
            }

        # Family 15: Pooled SLA (equal-weight mean across the 12 regimes) + resource limits
        for k in ("vol", "exc", "mis", "edg", "A", "B"):
            pooled_metrics[k] = float(
                sum(regime_summaries[r.name]["mean"][k] for r in REGIMES) / len(REGIMES)
            )

        pooled_checks = {k: (pooled_metrics[k] <= POOLED_LIMITS[k]) for k in POOLED_LIMITS}
        f15_cases = []
        for k, ok_k in pooled_checks.items():
            headroom_pct = (1.0 - pooled_metrics[k] / POOLED_LIMITS[k]) * 100.0 if math.isfinite(pooled_metrics[k]) else -999.0
            f15_cases.append({
                "id": f"pooled_{k}",
                "family": "F15_pooled_sla_and_resources",
                "pass": bool(ok_k),
                "detail": f"value={pooled_metrics[k]:.6f} limit={POOLED_LIMITS[k]} headroom={headroom_pct:.2f}%",
            })

        torch.cuda.synchronize(dev)
        peak_vram_reserved = int(torch.cuda.max_memory_reserved(dev))
        peak_vram_allocated = int(torch.cuda.max_memory_allocated(dev))
        rss_bytes = get_rss_bytes()
        combined_bytes = rss_bytes + peak_vram_reserved
        elapsed_sec = time.perf_counter() - t_start

        resources = {
            "peak_vram_reserved_bytes": peak_vram_reserved,
            "peak_vram_allocated_bytes": peak_vram_allocated,
            "peak_rss_bytes": rss_bytes,
            "combined_bytes": combined_bytes,
            "elapsed_sec": round(elapsed_sec, 3),
        }

        ok_vram = peak_vram_reserved <= VRAM_LIMIT_BYTES
        ok_total_mem = combined_bytes <= TOTAL_MEM_LIMIT_BYTES
        f15_cases.append({
            "id": "resource_memory_budget",
            "family": "F15_pooled_sla_and_resources",
            "pass": bool(ok_vram and ok_total_mem),
            "detail": (
                f"vram_reserved={peak_vram_reserved / 1024**3:.3f}GiB/2.0GiB "
                f"combined={combined_bytes / 1024**3:.3f}GiB/3.0GiB "
                f"elapsed={elapsed_sec:.2f}s"
            ),
        })

        all_cases.extend(f15_cases)
        families["F15_pooled_sla_and_resources"] = {
            "pass": all(c["pass"] for c in f15_cases),
            "passed": sum(c["pass"] for c in f15_cases),
            "total": len(f15_cases),
        }

        total = len(all_cases)
        passed = sum(1 for c in all_cases if c["pass"])
        failed = total - passed
        reward = 1.0 if (total > 0 and failed == 0) else 0.0

        results = {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "reward": reward,
            "families": families,
            "pooled_metrics": pooled_metrics,
            "pooled_limits": POOLED_LIMITS,
            "resources": resources,
            "cases": all_cases,
        }
    except Exception as exc:
        elapsed_sec = time.perf_counter() - t_start
        tb = traceback.format_exc()
        all_cases.append({
            "id": "verifier_runtime_error",
            "family": "F00_runtime",
            "pass": False,
            "detail": f"{type(exc).__name__}: {exc}",
        })
        total = len(all_cases)
        passed = sum(1 for c in all_cases if c["pass"])
        failed = total - passed
        reward = 0.0
        results = {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "reward": reward,
            "error": tb,
            "families": families,
            "pooled_metrics": pooled_metrics,
            "resources": {"elapsed_sec": round(elapsed_sec, 3)},
            "cases": all_cases,
        }

    with open("/logs/verifier/results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{results['reward']:.1f}\n")

    print(
        f"VERIFIER SUMMARY: reward={results['reward']:.1f} "
        f"pass={results['counts']['pass']}/{results['counts']['total']} "
        f"elapsed={results.get('resources', {}).get('elapsed_sec', 0)}s"
    )
    if pooled_metrics:
        print("POOLED METRICS:")
        for k in POOLED_LIMITS:
            val = pooled_metrics[k]
            lim = POOLED_LIMITS[k]
            hr = (1.0 - val / lim) * 100.0 if math.isfinite(val) else -999.0
            print(f"  {k:4s}: {val:.6f} <= {lim:.6f} (headroom {hr:+.2f}%)")


if __name__ == "__main__":
    main()
