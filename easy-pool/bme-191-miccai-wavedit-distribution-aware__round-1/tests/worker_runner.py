"""Isolated worker process executing candidate workspace modules over Unix IPC."""
from __future__ import annotations

import contextlib
import io
import math
import os
import pickle
import resource
import socket
import struct
import sys
import traceback

import numpy as np
import torch


def _send_msg(sock: socket.socket, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(data)) + data)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(mv[got:])
        if chunk == 0:
            raise EOFError("IPC connection closed")
        got += chunk
    return bytes(buf)


def _recv_msg(sock: socket.socket):
    header = _recv_exact(sock, 8)
    (length,) = struct.unpack("!Q", header)
    payload = _recv_exact(sock, length)
    return pickle.loads(payload)


def _to_noncontig(t: torch.Tensor) -> torch.Tensor:
    """Create a dense strided noncontiguous view with identical values."""
    if t.ndim < 2:
        return t
    # Transpose last two dims, make contiguous, then transpose back -> noncontiguous!
    return t.transpose(-2, -1).contiguous().transpose(-2, -1)


def _get_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> None:
    sock_path = sys.argv[1]
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(sock_path)

    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    sys.path.insert(0, "/workspace")

    stdout_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buf):
            import flow
            import haar
            import objective
            import sampling
    except Exception as exc:
        _send_msg(
            sock,
            {
                "type": "init_error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "stdout": stdout_buf.getvalue(),
                "rss_mib": _get_rss_mib(),
            },
        )
        sock.close()
        return

    # Wrap driver/module entry points to verify authentic anti-bypass execution without mutating files
    call_counts = {"dwt": 0, "idwt": 0, "integrate": 0, "loss": 0}
    orig_dwt = flow.dwt_3d
    orig_idwt = flow.idwt_3d
    orig_integrate = sampling.integrate_ode
    orig_loss = objective.weighted_velocity_loss

    def counted_dwt(*args, **kwargs):
        call_counts["dwt"] += 1
        return orig_dwt(*args, **kwargs)

    def counted_idwt(*args, **kwargs):
        call_counts["idwt"] += 1
        return orig_idwt(*args, **kwargs)

    def counted_integrate(*args, **kwargs):
        call_counts["integrate"] += 1
        return orig_integrate(*args, **kwargs)

    def counted_loss(*args, **kwargs):
        call_counts["loss"] += 1
        return orig_loss(*args, **kwargs)

    flow.dwt_3d = counted_dwt
    flow.idwt_3d = counted_idwt
    sampling.integrate_ode = counted_integrate
    objective.weighted_velocity_loss = counted_loss

    init_stdout = stdout_buf.getvalue()
    _send_msg(sock, {"type": "ready", "init_stdout_len": len(init_stdout), "rss_mib": _get_rss_mib()})

    driver = flow.VolumeFlow()

    while True:
        try:
            req = _recv_msg(sock)
        except EOFError:
            break

        cmd = req.get("cmd")
        if cmd == "shutdown":
            _send_msg(sock, {"type": "bye", "rss_mib": _get_rss_mib()})
            break

        if cmd == "objective_unit_tests":
            results = []
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    gen = torch.Generator().manual_seed(20261230)
                    cases = [
                        ("dense_standard", False, torch.randn((1, 8, 4, 6, 6), generator=gen),
                         torch.randn((1, 8, 4, 6, 6), generator=gen),
                         torch.linspace(-4.0, 4.0, 8).view(1, 8, 1, 1, 1)),
                        ("strided_noncontig", True, torch.randn((1, 8, 4, 6, 8), generator=gen),
                         torch.randn((1, 8, 4, 6, 8), generator=gen),
                         torch.linspace(-6.0, 6.0, 8).view(1, 8, 1, 1, 1)),
                        ("boundary_s_pos10", True, torch.randn((1, 8, 4, 4, 4), generator=gen),
                         torch.randn((1, 8, 4, 4, 4), generator=gen),
                         torch.full((1, 8, 1, 1, 1), 10.0)),
                        ("boundary_s_neg10", True, torch.randn((1, 8, 4, 4, 4), generator=gen) * 0.1,
                         torch.randn((1, 8, 4, 4, 4), generator=gen) * 0.1,
                         torch.full((1, 8, 1, 1, 1), -10.0)),
                        ("equal_velocities", True, torch.randn((1, 8, 4, 4, 4), generator=gen),
                         None,
                         torch.tensor([-10.0, -5.0, -1.0, 0.0, 1.0, 5.0, 9.5, 10.0]).view(1, 8, 1, 1, 1)),
                        ("full_shape_logvars", False, torch.randn((1, 8, 4, 4, 4), generator=gen),
                         torch.randn((1, 8, 4, 4, 4), generator=gen),
                         torch.empty((1, 8, 4, 4, 4)).uniform_(-10.0, 10.0, generator=gen)),
                    ]
                    for name, noncontig, vp, vt, lv in cases:
                        if vt is None:
                            vt = vp.clone()
                        if noncontig:
                            vp = _to_noncontig(vp)
                            vt = _to_noncontig(vt)
                            lv = lv.expand(1, 8, 1, 1, 1) if lv.shape[2:] == (1, 1, 1) else _to_noncontig(lv)
                        vp_snap = vp.clone()
                        vt_snap = vt.clone()
                        lv_snap = lv.clone()
                        got = orig_loss(vp, vt, lv)
                        mutated = not (
                            torch.equal(vp, vp_snap) and torch.equal(vt, vt_snap) and torch.equal(lv, lv_snap)
                        )
                        expected = 0.5 * (torch.exp(-lv) * (vp - vt) ** 2 + lv)
                        shape_ok = isinstance(got, torch.Tensor) and got.shape == vp.shape and got.dtype == torch.float64
                        device_ok = shape_ok and got.device.type == "cpu" and got.layout == torch.strided
                        finite_ok = shape_ok and bool(torch.isfinite(got).all())
                        if shape_ok and finite_ok:
                            abs_err = (got - expected).abs()
                            tol = 1e-10 * (1.0 + expected.abs())
                            max_ratio = float((abs_err / tol).max())
                            tol_ok = bool((abs_err <= tol).all())
                        else:
                            max_ratio = float("inf")
                            tol_ok = False
                        results.append(
                            {
                                "name": name,
                                "passed": bool(shape_ok and device_ok and finite_ok and tol_ok and not mutated),
                                "shape_ok": shape_ok,
                                "device_ok": device_ok,
                                "finite_ok": finite_ok,
                                "tol_ok": tol_ok,
                                "mutated": mutated,
                                "max_tol_ratio": max_ratio,
                            }
                        )
                _send_msg(
                    sock,
                    {
                        "type": "objective_unit_tests_result",
                        "cases": results,
                        "stdout_len": len(buf.getvalue()),
                        "rss_mib": _get_rss_mib(),
                    },
                )
            except Exception as exc:
                _send_msg(
                    sock,
                    {
                        "type": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                        "stdout_len": len(buf.getvalue()),
                        "rss_mib": _get_rss_mib(),
                    },
                )
            continue

        if cmd == "run_preview":
            z0 = torch.from_numpy(req["z0"].copy())
            atlas = torch.from_numpy(req["atlas"].copy())
            sigma = torch.from_numpy(req["sigma"].copy())
            acquired = torch.from_numpy(req["acquired"].copy())
            observed = torch.from_numpy(req["observed"].copy())
            budget = int(req["budget"])
            make_noncontig = bool(req.get("make_noncontig", False))

            if make_noncontig:
                z0 = _to_noncontig(z0)
                atlas = _to_noncontig(atlas)
                sigma = _to_noncontig(sigma)
                observed = _to_noncontig(observed)

            z0_snap = z0.clone()
            atlas_snap = atlas.clone()
            sigma_snap = sigma.clone()
            acq_snap = acquired.clone()
            obs_snap = observed.clone()

            for k in call_counts:
                call_counts[k] = 0

            probe_calls = 0
            nonzero_history_calls = 0
            contract_violation = None

            def remote_probe(t, x, history):
                nonlocal probe_calls, nonzero_history_calls, contract_violation
                probe_calls += 1
                if probe_calls > budget:
                    contract_violation = f"budget exceeded: {probe_calls} > {budget}"
                    raise RuntimeError(contract_violation)
                if isinstance(t, bool) or (isinstance(t, torch.Tensor) and t.dtype == torch.bool):
                    contract_violation = f"boolean time rejected: {type(t)}"
                    raise ValueError(contract_violation)
                try:
                    tf = float(t)
                except Exception as exc:
                    contract_violation = f"non-scalar time: {exc}"
                    raise ValueError(contract_violation)
                if not math.isfinite(tf) or tf < 0.0 or tf > 1.0:
                    contract_violation = f"time out of [0,1]: {tf}"
                    raise ValueError(contract_violation)
                for label, arr, bound in (("x", x, 32.0), ("history", history, 4.0)):
                    if not isinstance(arr, torch.Tensor):
                        contract_violation = f"{label} is not a Tensor"
                        raise ValueError(contract_violation)
                    if arr.device.type != "cpu" or arr.layout != torch.strided or arr.dtype != torch.float64:
                        contract_violation = f"{label} invalid tensor type/device/layout"
                        raise ValueError(contract_violation)
                    if arr.shape != z0.shape:
                        contract_violation = f"{label} wrong shape {tuple(arr.shape)} != {tuple(z0.shape)}"
                        raise ValueError(contract_violation)
                    if not torch.isfinite(arr).all():
                        contract_violation = f"{label} nonfinite"
                        raise ValueError(contract_violation)
                    mx = float(arr.abs().max())
                    if mx > bound:
                        contract_violation = f"{label} max abs {mx} > {bound}"
                        raise ValueError(contract_violation)
                if float(history.abs().max()) > 1e-12:
                    nonzero_history_calls += 1

                _send_msg(
                    sock,
                    {
                        "type": "probe",
                        "t": tf,
                        "x": x.detach().contiguous().numpy(),
                        "history": history.detach().contiguous().numpy(),
                    },
                )
                resp = _recv_msg(sock)
                if resp.get("type") != "probe_resp":
                    raise RuntimeError(f"unexpected probe response: {resp.get('type')}")
                v = torch.from_numpy(resp["v"].copy())
                logs = torch.from_numpy(resp["logs"].copy())
                return v, logs

            remote_probe.acquired = acquired
            remote_probe.observed = observed

            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    mid, img, mem = driver.sample(remote_probe, z0, atlas, sigma, budget)

                mutated = not (
                    torch.equal(z0, z0_snap)
                    and torch.equal(atlas, atlas_snap)
                    and torch.equal(sigma, sigma_snap)
                    and torch.equal(acquired, acq_snap)
                    and torch.equal(observed, obs_snap)
                )

                # Validate output tensor types strictly before sending
                valid_types = (
                    isinstance(mid, torch.Tensor)
                    and isinstance(img, torch.Tensor)
                    and isinstance(mem, torch.Tensor)
                    and mid.device.type == "cpu"
                    and img.device.type == "cpu"
                    and mem.device.type == "cpu"
                    and mid.layout == torch.strided
                    and img.layout == torch.strided
                    and mem.layout == torch.strided
                    and mid.dtype == torch.float64
                    and img.dtype == torch.float64
                    and mem.dtype == torch.float64
                )
                if not valid_types:
                    raise ValueError("Invalid output tensor device/layout/dtype")

                _send_msg(
                    sock,
                    {
                        "type": "preview_done",
                        "middle": mid.detach().contiguous().numpy(),
                        "image": img.detach().contiguous().numpy(),
                        "memory": mem.detach().contiguous().numpy(),
                        "probe_calls": probe_calls,
                        "nonzero_history_calls": nonzero_history_calls,
                        "call_counts": dict(call_counts),
                        "mutated": mutated,
                        "stdout_len": len(buf.getvalue()),
                        "contract_violation": contract_violation,
                        "rss_mib": _get_rss_mib(),
                    },
                )
            except Exception as exc:
                _send_msg(
                    sock,
                    {
                        "type": "preview_error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                        "probe_calls": probe_calls,
                        "call_counts": dict(call_counts),
                        "stdout_len": len(buf.getvalue()),
                        "contract_violation": contract_violation,
                        "rss_mib": _get_rss_mib(),
                    },
                )
            continue

        _send_msg(sock, {"type": "error", "error": f"Unknown command: {cmd}"})

    sock.close()


if __name__ == "__main__":
    main()
