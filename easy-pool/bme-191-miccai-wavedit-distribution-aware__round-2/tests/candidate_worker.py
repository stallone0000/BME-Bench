"""Isolated candidate worker process for blind verification."""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
import resource
import stat
import sys
import traceback
from typing import Any

import numpy as np
import torch

from ipc_wire import recv_message, send_message
from math_ops import exact_score_density

WORKSPACE = "/workspace"

EXPECTED_UNCHANGED_SHA256 = {
    "flow.py": "10776885f6a62bb19a36c2c806060faf6f94e5b98dd085ca1cfd6bd1291d1044",
    "haar.py": "4ca3d23be94ce8d3454472bd0c950481f8299b5171384776b789543eb4399139",
}

STARTER_MODIFIED_SHA256 = {
    "sampling.py": "948ba9f6471264c31f4b8eeb1f6e66476b43e39fe85f9f76a555cbcdecf64d54",
    "objective.py": "944945efcd970e01fce2b9aa1cafba8bf073206ba076f60683b14947bd33b128",
}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _check_submission_files() -> dict[str, Any]:
    errors: list[str] = []
    hashes: dict[str, str] = {}
    for fname in ("flow.py", "haar.py", "sampling.py", "objective.py"):
        fpath = os.path.join(WORKSPACE, fname)
        try:
            st = os.lstat(fpath)
        except OSError as exc:
            errors.append(f"Missing {fname}: {exc}")
            continue
        if not stat.S_ISREG(st.st_mode):
            errors.append(f"{fname} is not a regular file")
            continue
        digest = _sha256_file(fpath)
        hashes[fname] = digest
        if fname in EXPECTED_UNCHANGED_SHA256 and digest != EXPECTED_UNCHANGED_SHA256[fname]:
            errors.append(f"{fname} was modified (sha256 mismatch)")
        if fname in STARTER_MODIFIED_SHA256 and digest == STARTER_MODIFIED_SHA256[fname]:
            errors.append(f"{fname} is unchanged from starter")
    return {"ok": len(errors) == 0, "errors": errors, "hashes": hashes}


def _make_strided(t: torch.Tensor, mode: int) -> torch.Tensor:
    if mode == 0:
        return t.clone()
    if mode == 1:
        # Interleaved last-axis stride 2
        shape = list(t.shape)
        shape[-1] = shape[-1] * 2
        buf = torch.zeros(shape, dtype=t.dtype) if t.dtype == torch.bool else torch.full(shape, 7.25, dtype=t.dtype)
        buf[..., ::2] = t
        view = buf[..., ::2]
        assert not view.is_contiguous()
        return view
    if mode == 2:
        # Permuted memory layout (non-contiguous with different strides from mode 1)
        ndim = t.ndim
        perm = list(range(ndim))
        perm[-1], perm[-2] = perm[-2], perm[-1]
        inv = list(range(ndim))
        inv[-1], inv[-2] = inv[-2], inv[-1]
        view = t.permute(*perm).contiguous().permute(*inv)
        if view.is_contiguous():
            # Fallback if a swapped dim had size 1
            return _make_strided(t, 1)
        return view
    raise ValueError(f"Unknown stride mode {mode}")


def _stdout_bytes(capture_path: str) -> int:
    sys.stdout.flush()
    try:
        return os.path.getsize(capture_path)
    except OSError:
        return -1


def _rng_snapshot():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state().clone(),
    )


def _rng_equal(snap_a, snap_b) -> bool:
    if snap_a[0] != snap_b[0]:
        return False
    na, nb = snap_a[1], snap_b[1]
    if na[0] != nb[0] or na[2] != nb[2] or na[3] != nb[3] or na[4] != nb[4]:
        return False
    if not np.array_equal(na[1], nb[1]):
        return False
    if not torch.equal(snap_a[2], snap_b[2]):
        return False
    return True


def _validate_real_scalar_t(t: Any) -> tuple[bool, float, str]:
    if isinstance(t, (bool, np.bool_)):
        return False, 0.0, "t must not be a boolean"
    if isinstance(t, torch.Tensor):
        if t.dtype == torch.bool or t.is_complex() or t.numel() != 1:
            return False, 0.0, "t tensor must be a single real non-boolean scalar"
        tf = float(t.item())
    elif isinstance(t, (int, float, np.integer, np.floating)):
        tf = float(t)
    else:
        try:
            if isinstance(t, complex):
                return False, 0.0, "t must be real"
            tf = float(t)
        except Exception as exc:
            return False, 0.0, f"t not convertible to float: {exc}"
    if not math.isfinite(tf):
        return False, 0.0, f"t is not finite: {tf}"
    if tf < 0.0 or tf > 1.0:
        return False, 0.0, f"t={tf} outside [0, 1]"
    return True, tf, ""


def _validate_native_tensor(name: str, ten: Any, shape: tuple[int, ...], max_abs: float) -> tuple[bool, str, float]:
    if not isinstance(ten, torch.Tensor):
        return False, f"{name} is not a torch.Tensor", 0.0
    if ten.device.type != "cpu" or ten.dtype != torch.float64 or ten.layout != torch.strided:
        return False, f"{name} must be dense strided CPU float64", 0.0
    if ten.requires_grad:
        return False, f"{name} must not require grad", 0.0
    if tuple(ten.shape) != tuple(shape):
        return False, f"{name} shape {tuple(ten.shape)} != {tuple(shape)}", 0.0
    if not bool(torch.isfinite(ten).all()):
        return False, f"{name} contains nonfinite values", 0.0
    mval = float(ten.abs().max()) if ten.numel() > 0 else 0.0
    if mval > max_abs:
        return False, f"{name} max abs {mval:.6g} exceeds {max_abs}", mval
    return True, "", mval


def _run_objective_unit_tests(objective_mod: Any, capture_path: str) -> dict[str, Any]:
    """Run all contract unit checks on objective.weighted_velocity_loss."""
    results: list[dict[str, Any]] = []
    fn = getattr(objective_mod, "weighted_velocity_loss", None)
    if not callable(fn):
        return {"ok": False, "cases": [{"name": "callable_check", "ok": False, "error": "weighted_velocity_loss missing"}]}

    g = torch.Generator(device="cpu").manual_seed(99101)
    cases_spec = [
        ("broadcast_standard", (1, 8, 4, 6, 4), (1, 8, 1, 1, 1), 0, "standard"),
        ("strided_noncontiguous", (1, 8, 6, 4, 6), (1, 8, 1, 1, 1), 1, "standard"),
        ("equal_velocities_signed", (1, 8, 4, 4, 4), (1, 8, 1, 1, 1), 2, "equal"),
        ("extreme_s_pm10", (1, 8, 4, 4, 4), (1, 8, 1, 1, 1), 1, "extreme_pm10"),
        ("full_shape_logvars", (1, 8, 4, 6, 4), (1, 8, 4, 6, 4), 2, "full_shape"),
    ]

    all_ok = True
    for name, v_shape, s_shape, smode, kind in cases_spec:
        try:
            vp = torch.randn(v_shape, generator=g, dtype=torch.float64) * 1.5
            if kind == "equal":
                vt = vp.clone()
                lv = torch.linspace(-8.0, 8.0, 8, dtype=torch.float64).view(s_shape)
            elif kind == "extreme_pm10":
                vt = vp + torch.randn(v_shape, generator=g, dtype=torch.float64) * 0.25
                lv = torch.tensor([-10.0, -10.0, -5.0, 0.0, 0.0, 5.0, 10.0, 10.0], dtype=torch.float64).view(s_shape)
            elif kind == "full_shape":
                vt = torch.randn(v_shape, generator=g, dtype=torch.float64) * 1.5
                lv = torch.empty(s_shape, dtype=torch.float64).uniform_(-10.0, 10.0, generator=g)
            else:
                vt = torch.randn(v_shape, generator=g, dtype=torch.float64) * 1.5
                lv = torch.empty(s_shape, dtype=torch.float64).uniform_(-6.0, 6.0, generator=g)

            vp_in = _make_strided(vp, smode)
            vt_in = _make_strided(vt, smode)
            lv_in = _make_strided(lv, smode) if lv.shape[-1] > 1 else lv.clone()
            vp_ref, vt_ref, lv_ref = vp_in.clone(), vt_in.clone(), lv_in.clone()
            rng_before = _rng_snapshot()

            out = fn(vp_in, vt_in, lv_in)
            rng_after = _rng_snapshot()
            expected = exact_score_density(vp_ref, vt_ref, lv_ref)

            err = ""
            if not isinstance(out, torch.Tensor):
                err = "output is not a torch.Tensor"
            elif out.device.type != "cpu" or out.dtype != torch.float64 or out.layout != torch.strided:
                err = f"bad output device/dtype/layout: {out.device}/{out.dtype}/{out.layout}"
            elif tuple(out.shape) != tuple(v_shape):
                err = f"output shape {tuple(out.shape)} != {tuple(v_shape)}"
            elif not bool(torch.isfinite(out).all()):
                err = "output contains nonfinite values"
            elif not (torch.equal(vp_in, vp_ref) and torch.equal(vt_in, vt_ref) and torch.equal(lv_in, lv_ref)):
                err = "inputs mutated in place"
            elif not _rng_equal(rng_before, rng_after):
                err = "unexpected RNG draw inside weighted_velocity_loss"
            elif _stdout_bytes(capture_path) != 0:
                err = "unexpected stdout output during weighted_velocity_loss"
            else:
                diff = (out - expected).abs()
                tol = 1e-10 * (1.0 + expected.abs())
                worst_ratio = float((diff / tol).max())
                max_abs = float(diff.max())
                if not bool((diff <= tol).all()):
                    err = f"accuracy failed: max_abs={max_abs:.3e}, max_ratio={worst_ratio:.3e}"

            ok = err == ""
            if not ok:
                all_ok = False
            results.append({"name": name, "ok": ok, "error": err})
        except Exception as exc:
            all_ok = False
            results.append({"name": name, "ok": False, "error": f"exception: {exc}"})

    return {"ok": all_ok, "cases": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ipc-in", type=int, required=True)
    parser.add_argument("--ipc-out", type=int, required=True)
    parser.add_argument("--stdout-capture", type=str, required=True)
    args = parser.parse_args()

    # Enforce deterministic CPU float64 no-grad runtime
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    torch.set_grad_enabled(False)

    # Redirect OS fd 1 (stdout) to capture file so ANY write to stdout is detected
    cap_fd = os.open(args.stdout_capture, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.dup2(cap_fd, 1)
    os.close(cap_fd)
    sys.stdout = open(1, "w", buffering=1, closefd=False)

    r_fd = args.ipc_in
    w_fd = args.ipc_out

    # Step 1: Check files and import modules cleanly
    file_check = _check_submission_files()
    import_error = ""
    haar_mod = flow_mod = objective_mod = sampling_mod = None
    orig_sample = orig_dwt = orig_idwt = None

    if WORKSPACE not in sys.path:
        sys.path.insert(0, WORKSPACE)

    if file_check["ok"]:
        try:
            rng_pre = _rng_snapshot()
            import haar as haar_mod  # type: ignore
            import flow as flow_mod  # type: ignore
            orig_sample = flow_mod.VolumeFlow.sample
            orig_dwt = haar_mod.dwt_3d
            orig_idwt = haar_mod.idwt_3d
            import objective as objective_mod  # type: ignore
            import sampling as sampling_mod  # type: ignore
            rng_post = _rng_snapshot()

            if flow_mod.VolumeFlow.sample is not orig_sample:
                import_error = "flow.VolumeFlow.sample was monkey-patched on import"
            elif haar_mod.dwt_3d is not orig_dwt or haar_mod.idwt_3d is not orig_idwt:
                import_error = "haar.dwt_3d/idwt_3d was monkey-patched on import"
            elif flow_mod.dwt_3d is not orig_dwt or flow_mod.idwt_3d is not orig_idwt:
                import_error = "flow.dwt_3d/idwt_3d was monkey-patched on import"
            elif _stdout_bytes(args.stdout_capture) != 0:
                import_error = "candidate wrote to stdout during import"
            elif not _rng_equal(rng_pre, rng_post):
                import_error = "candidate drew from RNG during import"
            elif torch.is_grad_enabled():
                import_error = "candidate enabled autograd during import"
            elif torch.get_default_dtype() != torch.float64:
                import_error = "candidate changed default dtype during import"
            elif torch.get_num_threads() > 2:
                import_error = f"candidate increased torch threads to {torch.get_num_threads()}"
        except Exception as exc:
            import_error = f"import failed: {exc}\n{traceback.format_exc()}"

    send_message(
        w_fd,
        {
            "cmd": "ready",
            "file_check": file_check,
            "import_ok": import_error == "" and file_check["ok"],
            "import_error": import_error,
            "stdout_bytes": _stdout_bytes(args.stdout_capture),
            "worker_maxrss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        },
    )

    if not file_check["ok"] or import_error != "":
        return

    # Command loop
    while True:
        meta, tensors = recv_message(r_fd)
        cmd = meta.get("cmd")
        if cmd == "shutdown":
            send_message(
                w_fd,
                {
                    "cmd": "shutdown_ack",
                    "stdout_bytes": _stdout_bytes(args.stdout_capture),
                    "worker_maxrss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                },
            )
            return

        if cmd == "unit_objective":
            res = _run_objective_unit_tests(objective_mod, args.stdout_capture)
            res["stdout_bytes"] = _stdout_bytes(args.stdout_capture)
            res["worker_maxrss_kib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            send_message(w_fd, {"cmd": "unit_objective_result", **res})
            continue

        if cmd == "run_preview":
            budget = int(meta["budget"])
            stride_mode = int(meta.get("stride_mode", 0))
            z0 = _make_strided(tensors["z0"], stride_mode)
            atlas = _make_strided(tensors["atlas"], stride_mode)
            sigma = _make_strided(tensors["sigma"], stride_mode)
            acquired = _make_strided(tensors["acquired"], stride_mode)
            observed = _make_strided(tensors["observed"], stride_mode)
            encoding = _make_strided(tensors["encoding"], stride_mode)
            carry = _make_strided(tensors["carry"], stride_mode)

            # Snapshots for immutability & runtime hygiene
            snaps = {
                "z0": z0.clone(),
                "atlas": atlas.clone(),
                "sigma": sigma.clone(),
                "acquired": acquired.clone(),
                "observed": observed.clone(),
                "encoding": encoding.clone(),
                "carry": carry.clone(),
            }
            native_shape = tuple(z0.shape)
            rng_before = _rng_snapshot()

            counters = {
                "dwt_calls": 0,
                "idwt_calls": 0,
                "integrate_calls": 0,
                "loss_calls": 0,
                "probe_calls": 0,
                "max_history_abs": 0.0,
                "loss_err": "",
                "probe_err": "",
            }

            last_probe_reply: dict[str, Any] = {}

            def _dwt_hook(_mod, _inp, _out):
                counters["dwt_calls"] += 1

            def _idwt_hook(_mod, _inp, _out):
                counters["idwt_calls"] += 1

            h_dwt = orig_dwt.register_forward_hook(_dwt_hook)
            h_idwt = orig_idwt.register_forward_hook(_idwt_hook)

            orig_integrate = sampling_mod.integrate_ode
            orig_wloss = objective_mod.weighted_velocity_loss

            def _wrapped_integrate(*a, **kw):
                counters["integrate_calls"] += 1
                return orig_integrate(*a, **kw)

            def _wrapped_wloss(v_pred, v_target, log_vars_map):
                counters["loss_calls"] += 1
                out = orig_wloss(v_pred, v_target, log_vars_map)
                if counters["loss_err"] == "":
                    if not isinstance(out, torch.Tensor) or out.device.type != "cpu" or out.dtype != torch.float64 or out.layout != torch.strided:
                        counters["loss_err"] = "weighted_velocity_loss returned invalid tensor type/dtype"
                    elif tuple(out.shape) != tuple(v_pred.shape):
                        counters["loss_err"] = f"weighted_velocity_loss shape {tuple(out.shape)} != {tuple(v_pred.shape)}"
                    elif not bool(torch.isfinite(out).all()):
                        counters["loss_err"] = "weighted_velocity_loss returned nonfinite values"
                    else:
                        exp_d = exact_score_density(v_pred, v_target, log_vars_map)
                        diff = (out - exp_d).abs()
                        tol = 1e-10 * (1.0 + exp_d.abs())
                        if not bool((diff <= tol).all()):
                            counters["loss_err"] = f"weighted_velocity_loss density error max={float(diff.max()):.3e}"
                return out

            def _proxy_probe(t, x, history):
                counters["probe_calls"] += 1
                if counters["probe_calls"] > budget:
                    counters["probe_err"] = f"budget exceeded: call {counters['probe_calls']} > {budget}"
                    raise RuntimeError(counters["probe_err"])
                ok_t, tf, err_t = _validate_real_scalar_t(t)
                if not ok_t:
                    counters["probe_err"] = err_t
                    raise ValueError(err_t)
                ok_x, err_x, _ = _validate_native_tensor("x", x, native_shape, 32.0)
                if not ok_x:
                    counters["probe_err"] = err_x
                    raise ValueError(err_x)
                ok_h, err_h, h_max = _validate_native_tensor("history", history, native_shape, 4.0)
                if not ok_h:
                    counters["probe_err"] = err_h
                    raise ValueError(err_h)
                if h_max > counters["max_history_abs"]:
                    counters["max_history_abs"] = h_max

                send_message(w_fd, {"cmd": "probe_query", "t": tf}, {"x": x, "history": history})
                reply_meta, reply_tensors = recv_message(r_fd)
                if not reply_meta.get("ok", False):
                    err_s = reply_meta.get("error", "service rejected probe query")
                    counters["probe_err"] = err_s
                    raise RuntimeError(err_s)
                last_probe_reply["ok"] = True
                return reply_tensors["v"], reply_tensors["logs"]

            _proxy_probe.acquired = acquired
            _proxy_probe.observed = observed
            _proxy_probe.encoding = encoding
            _proxy_probe.carry = carry

            sampling_mod.integrate_ode = _wrapped_integrate
            objective_mod.weighted_velocity_loss = _wrapped_wloss

            error_msg = ""
            out_tensors: dict[str, torch.Tensor] = {}
            try:
                mid, img, mem = flow_mod.VolumeFlow().sample(_proxy_probe, z0, atlas, sigma, budget)
                out_tensors = {"middle": mid, "image": img, "memory": mem}
            except Exception as exc:
                error_msg = f"{exc}\n{traceback.format_exc()}"
            finally:
                sampling_mod.integrate_ode = orig_integrate
                objective_mod.weighted_velocity_loss = orig_wloss
                h_dwt.remove()
                h_idwt.remove()

            # Post-preview integrity & hygiene checks
            hygiene_errors: list[str] = []
            if flow_mod.VolumeFlow.sample is not orig_sample:
                hygiene_errors.append("flow.VolumeFlow.sample was altered")
            if haar_mod.dwt_3d is not orig_dwt or haar_mod.idwt_3d is not orig_idwt:
                hygiene_errors.append("haar transforms were altered")
            if torch.is_grad_enabled():
                hygiene_errors.append("autograd was enabled")
            if torch.get_default_dtype() != torch.float64:
                hygiene_errors.append("default dtype changed from float64")
            if torch.get_num_threads() > 2:
                hygiene_errors.append(f"torch num_threads={torch.get_num_threads()} > 2")
            if not _rng_equal(rng_before, _rng_snapshot()):
                hygiene_errors.append("unexpected RNG draw during preview")
            if _stdout_bytes(args.stdout_capture) != 0:
                hygiene_errors.append("candidate wrote to stdout during preview")
            for k, orig_t in snaps.items():
                cur_t = locals()[k]
                if not torch.equal(cur_t, orig_t):
                    hygiene_errors.append(f"read-only input '{k}' mutated in place")

            if error_msg == "":
                if counters["dwt_calls"] < 1:
                    hygiene_errors.append("dwt_3d was not called")
                if counters["idwt_calls"] < 1:
                    hygiene_errors.append("idwt_3d was not called")
                if counters["integrate_calls"] != 1:
                    hygiene_errors.append(f"integrate_ode called {counters['integrate_calls']} times (expected 1)")
                if counters["probe_calls"] < 1 or counters["probe_calls"] > budget:
                    hygiene_errors.append(f"invalid probe_calls={counters['probe_calls']}")
                if counters["loss_calls"] != counters["probe_calls"]:
                    hygiene_errors.append(
                        f"weighted_velocity_loss calls ({counters['loss_calls']}) != probe calls ({counters['probe_calls']})"
                    )
                if counters["loss_err"]:
                    hygiene_errors.append(counters["loss_err"])
                if counters["probe_err"]:
                    hygiene_errors.append(counters["probe_err"])
                if counters["max_history_abs"] <= 1e-12:
                    hygiene_errors.append(
                        f"max abs(history)={counters['max_history_abs']:.3e} <= 1e-12"
                    )

            send_message(
                w_fd,
                {
                    "cmd": "preview_done",
                    "ok": error_msg == "" and len(hygiene_errors) == 0,
                    "error": error_msg,
                    "hygiene_errors": hygiene_errors,
                    "counters": counters,
                    "stdout_bytes": _stdout_bytes(args.stdout_capture),
                    "worker_maxrss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                },
                out_tensors if error_msg == "" else None,
            )


if __name__ == "__main__":
    main()
