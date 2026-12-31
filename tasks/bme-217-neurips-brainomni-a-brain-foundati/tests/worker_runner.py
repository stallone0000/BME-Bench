"""Isolated unprivileged worker harness communicating strictly via dedicated pipe FDs."""
import argparse
import io
import json
import os
import resource
import struct
import sys
import time
import traceback
import numpy as np


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            return b""
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    total = 0
    while total < len(view):
        written = os.write(fd, view[total:])
        if written <= 0:
            raise RuntimeError("Pipe write failed")
        total += written


def _send_frame(fd: int, meta: dict, payload: bytes = b"") -> None:
    meta_bytes = json.dumps(meta).encode("utf-8")
    header = struct.pack(">QQ", len(meta_bytes), len(payload))
    _write_all(fd, header)
    _write_all(fd, meta_bytes)
    if payload:
        _write_all(fd, payload)


def _recv_frame(fd: int):
    header = _read_exact(fd, 16)
    if not header:
        return None, b""
    meta_len, payload_len = struct.unpack(">QQ", header)
    meta_bytes = _read_exact(fd, meta_len)
    payload = _read_exact(fd, payload_len) if payload_len > 0 else b""
    return json.loads(meta_bytes.decode("utf-8")), payload


def _snapshot_dict(d: dict):
    snap = {}
    for k, v in d.items():
        snap[k] = (type(v), v.dtype, v.shape, v.tobytes())
    return snap


def _verify_p_unmutated(p: dict, snap: dict, expected_L: np.ndarray):
    expected_keys = set(snap.keys()) | {"L"}
    actual_keys = set(p.keys())
    if actual_keys != expected_keys:
        return f"Input dict keys mutated: expected {sorted(expected_keys)}, got {sorted(actual_keys)}"
    for k, (tp, dt, sh, raw) in snap.items():
        v = p[k]
        if type(v) is not tp or v.dtype != dt or v.shape != sh or v.tobytes() != raw:
            return f"Input array '{k}' was mutated"
    L_val = p["L"]
    if not isinstance(L_val, np.ndarray) or L_val.dtype != expected_L.dtype or L_val.shape != expected_L.shape or L_val.tobytes() != expected_L.tobytes():
        return "Input array 'L' was mutated"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmd-fd", type=int, required=True)
    parser.add_argument("--res-fd", type=int, required=True)
    args = parser.parse_args()

    cmd_fd = args.cmd_fd
    res_fd = args.res_fd

    # Import staged modules inside worker (counts toward first-call timeout as per CONTRACT.md)
    import run as staged_run
    import device as staged_device
    import codec as staged_codec

    while True:
        meta, payload = _recv_frame(cmd_fd)
        if meta is None or meta.get("cmd") == "quit":
            break
        check_pack_purity = bool(meta.get("check_pack_purity", False))
        t0 = time.monotonic()
        try:
            with np.load(io.BytesIO(payload), allow_pickle=False) as npz:
                p = {k: np.array(npz[k], copy=True) for k in npz.files}
            snap = _snapshot_dict(p)
            expected_L = staged_device.field(p["query"], p["gain"])

            z, words = staged_run.run(p)
            elapsed = time.monotonic() - t0

            mut_err = _verify_p_unmutated(p, snap, expected_L)
            if mut_err is not None:
                rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                _send_frame(res_fd, {"ok": False, "error": mut_err, "elapsed_sec": elapsed, "peak_rss_kib": rss_kib})
                continue

            if check_pack_purity:
                p_check = {k: np.array(v, copy=True) for k, v in p.items()}
                z_check = np.array(z, copy=True)
                z_raw = z_check.tobytes()
                words2 = staged_codec.RVQ().pack(p_check, z_check)
                if z_check.tobytes() != z_raw or z_check.shape != z.shape or z_check.dtype != z.dtype:
                    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                    _send_frame(res_fd, {"ok": False, "error": "RVQ.pack mutated its z argument", "elapsed_sec": elapsed, "peak_rss_kib": rss_kib})
                    continue
                mut_err2 = _verify_p_unmutated(p_check, snap, expected_L)
                if mut_err2 is not None:
                    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                    _send_frame(res_fd, {"ok": False, "error": f"RVQ.pack purity: {mut_err2}", "elapsed_sec": elapsed, "peak_rss_kib": rss_kib})
                    continue
                if not np.array_equal(words2, words):
                    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                    _send_frame(res_fd, {"ok": False, "error": "RVQ.pack non-deterministic on immediate repeat", "elapsed_sec": elapsed, "peak_rss_kib": rss_kib})
                    continue

            buf = io.BytesIO()
            np.savez(buf, z=z, words=words)
            out_bytes = buf.getvalue()
            rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            _send_frame(
                res_fd,
                {"ok": True, "elapsed_sec": elapsed, "peak_rss_kib": rss_kib},
                out_bytes,
            )
        except Exception as exc:
            elapsed = time.monotonic() - t0
            rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            tb = traceback.format_exc(limit=8)
            _send_frame(
                res_fd,
                {"ok": False, "error": f"{type(exc).__name__}: {exc}\n{tb}", "elapsed_sec": elapsed, "peak_rss_kib": rss_kib},
            )


if __name__ == "__main__":
    main()
