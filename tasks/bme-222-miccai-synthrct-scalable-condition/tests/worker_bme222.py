"""Persistent isolated worker process executing /workspace/pipeline.py for verification."""
from __future__ import annotations

import hashlib
import io
import os
import pickle
import resource
import struct
import sys
import traceback
import numpy as np
import torch


def _recv_msg(fd: int):
    hdr = b""
    while len(hdr) < 8:
        chunk = os.read(fd, 8 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    (n,) = struct.unpack("!Q", hdr)
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, min(65536, n - len(buf)))
        if not chunk:
            raise EOFError("truncated IPC message")
        buf.extend(chunk)
    return pickle.loads(bytes(buf))


def _send_msg(fd: int, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    payload = struct.pack("!Q", len(data)) + data
    view = memoryview(payload)
    sent = 0
    while sent < len(payload):
        w = os.write(fd, view[sent:])
        sent += w


def _make_readonly_scan(scan: dict) -> dict:
    ro = {}
    for k, v in scan.items():
        arr = np.array(v, dtype=np.float32, copy=True)
        arr.setflags(write=False)
        ro[k] = arr
    return ro


def main():
    in_fd = int(sys.argv[1])
    out_fd = int(sys.argv[2])

    sys.path.insert(0, "/workspace")
    os.chdir("/workspace")

    # Capture stdout strictly around every candidate call to verify zero stdout leakage
    orig_stdout = sys.stdout

    try:
        import pipeline
        import fusion
        import transform
    except Exception as exc:
        _send_msg(out_fd, {"ok": False, "error": f"import failed: {exc}", "tb": traceback.format_exc()})
        return

    # Record original protected method references right after import
    orig_build = fusion.Decoder._build_svf_canvas
    orig_refine = fusion.Decoder._refine_grouped_svf
    orig_decode = pipeline.decode
    orig_render = pipeline.render
    orig_stn = transform.SpatialTransform
    orig_int = transform.integrate_svf

    def _protected_intact() -> bool:
        return (
            fusion.Decoder._build_svf_canvas is orig_build
            and fusion.Decoder._refine_grouped_svf is orig_refine
            and pipeline.decode is orig_decode
            and pipeline.render is orig_render
            and transform.SpatialTransform is orig_stn
            and transform.integrate_svf is orig_int
        )

    _send_msg(out_fd, {"ok": True, "ready": True})

    while True:
        req = _recv_msg(in_fd)
        if req is None or req.get("cmd") == "quit":
            break
        cmd = req["cmd"]

        cap = io.StringIO()
        sys.stdout = cap
        try:
            if cmd == "decode":
                scan_ro = _make_readonly_scan(req["scan"])
                out = pipeline.decode(scan_ro)
                rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                leaked = cap.getvalue()
                _send_msg(out_fd, {
                    "ok": True,
                    "out": out,
                    "stdout_len": len(leaked),
                    "stdout_sample": leaked[:200],
                    "protected_intact": _protected_intact(),
                    "rss_mb": rss_mb,
                })

            elif cmd == "antibypass_probe":
                scan_ro = _make_readonly_scan(req["scan"])
                delta_v = req["delta_v"]  # (T, 3, D, H, W) float32
                S = scan_ro["raw"].shape[0]
                T = scan_ro["raw"].shape[1]
                L = scan_ro["raw"].shape[3]
                K = L // 2
                D, H, W = scan_ro["ct"].shape

                # 1. Verify Decoder() no-arg construction & non-patched bound methods
                counts = {"build": 0, "refine": 0}
                model = fusion.Decoder()
                inst_intact = (
                    getattr(model._refine_grouped_svf, "__func__", None) is orig_refine
                    and getattr(model._build_svf_canvas, "__func__", None) is orig_build
                )

                # Run exact assembly matching pipeline.decode
                with torch.no_grad():
                    cal = pipeline.check(model.calibrate(scan_ro), scan_ro["raw"].shape)
                    inst_intact = inst_intact and (
                        getattr(model._refine_grouped_svf, "__func__", None) is orig_refine
                        and getattr(model._build_svf_canvas, "__func__", None) is orig_build
                    )
                    cal_std = float(np.std(cal))
                    cal_abs_max = float(np.max(np.abs(cal)))
                    starts, padded_depth = pipeline._sliding_slab_starts(D, L, K)
                    moving_padded = np.pad(scan_ro["ct"], ((0, padded_depth - D), (0, 0), (0, 0)))
                    raw_slabs = torch.from_numpy(np.ascontiguousarray(cal))
                    svf_full = torch.empty(T, 3, padded_depth, H, W)
                    svf_full[:, :, :K] = raw_slabs[0, :, :, :K]
                    for idx in range(S - 1):
                        grouped = torch.stack([raw_slabs[idx], raw_slabs[idx + 1]], dim=1)
                        bridge = moving_padded[starts[idx]:starts[idx] + L + K]
                        bridge_t = torch.from_numpy(bridge[None, None]).expand(T, -1, -1, -1, -1)
                        counts["refine"] += 1
                        counts["build"] += 1
                        refined = model._refine_grouped_svf(grouped, bridge_t, model.residual, stride=K)
                        svf_full[:, :, starts[idx + 1]:starts[idx] + L] = refined[:, :, K:L]
                    svf_full[:, :, -K:] = raw_slabs[-1, :, :, K:]
                    merged1 = svf_full[:, :, :D].contiguous().numpy()
                    out1 = pipeline.check(
                        model.predict(
                            merged1, scan_ro["ct"], scan_ro["lung"],
                            scan_ro["code"], scan_ro["query"], scan_ro["spacing"],
                        ),
                        (len(scan_ro["query"]), 3, D, H, W),
                    )

                    # 2. Fresh decoder instance with smooth sinusoidal col(code) perturbation added to merged!
                    model2 = fusion.Decoder()
                    cal2 = pipeline.check(model2.calibrate(scan_ro), scan_ro["raw"].shape)
                    raw_slabs2 = torch.from_numpy(np.ascontiguousarray(cal2))
                    svf_full2 = torch.empty(T, 3, padded_depth, H, W)
                    svf_full2[:, :, :K] = raw_slabs2[0, :, :, :K]
                    for idx in range(S - 1):
                        grouped = torch.stack([raw_slabs2[idx], raw_slabs2[idx + 1]], dim=1)
                        bridge = moving_padded[starts[idx]:starts[idx] + L + K]
                        bridge_t = torch.from_numpy(bridge[None, None]).expand(T, -1, -1, -1, -1)
                        refined = model2._refine_grouped_svf(grouped, bridge_t, model2.residual, stride=K)
                        svf_full2[:, :, starts[idx + 1]:starts[idx] + L] = refined[:, :, K:L]
                    svf_full2[:, :, -K:] = raw_slabs2[-1, :, :, K:]
                    merged2 = svf_full2[:, :, :D].contiguous().numpy() + delta_v
                    out2 = pipeline.check(
                        model2.predict(
                            merged2, scan_ro["ct"], scan_ro["lung"],
                            scan_ro["code"], scan_ro["query"], scan_ro["spacing"],
                        ),
                        (len(scan_ro["query"]), 3, D, H, W),
                    )

                leaked = cap.getvalue()
                diff_rms = float(np.sqrt(np.mean((out2.astype(np.float64) - out1.astype(np.float64)) ** 2)))
                _send_msg(out_fd, {
                    "ok": True,
                    "refine_calls": counts["refine"],
                    "expected_refine_calls": S - 1,
                    "cal_std": cal_std,
                    "cal_abs_max": cal_abs_max,
                    "merged_perturb_response_rms": diff_rms,
                    "stdout_len": len(leaked),
                    "protected_intact": _protected_intact() and inst_intact,
                })
            else:
                _send_msg(out_fd, {"ok": False, "error": f"unknown cmd {cmd}"})
        except Exception as exc:
            _send_msg(out_fd, {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "tb": traceback.format_exc(),
                "stdout_len": len(cap.getvalue()),
            })
        finally:
            sys.stdout = orig_stdout


if __name__ == "__main__":
    main()
