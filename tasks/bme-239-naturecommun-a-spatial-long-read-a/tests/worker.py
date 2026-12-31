"""Isolated persistent inference worker for spatial long-read verification.

Runs under `python3 -I` with RLIMIT_AS = 2688 MiB and clean read-only module dir.
Communicates exclusively over dedicated binary pipe FDs so candidate stdout/stderr
cannot interfere with RPC framing. Enforces anti-bypass / anti-tamper invariants.
"""
from __future__ import annotations

import argparse
import copy
import os
import pickle
import resource
import struct
import sys
import traceback


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        data = os.read(fd, rem)
        if not data:
            raise EOFError("EOF on worker pipe")
        chunks.append(data)
        rem -= len(data)
    return b"".join(chunks)


def _recv_msg(fd: int):
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack("!Q", hdr)
    payload = _read_exact(fd, length)
    return pickle.loads(payload)


def _send_msg(fd: int, obj) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(payload))
    buf = hdr + payload
    view = memoryview(buf)
    total = 0
    while total < len(buf):
        n = os.write(fd, view[total:])
        if n <= 0:
            raise BrokenPipeError("Failed writing to verifier pipe")
        total += n


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--in-fd", type=int, required=True)
    parser.add_argument("--out-fd", type=int, required=True)
    parser.add_argument("--mem-limit-mb", type=int, default=2688)
    args = parser.parse_args()

    # Enforce address space limit before importing candidate modules
    limit_bytes = args.mem_limit_mb * 1024 * 1024
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard == resource.RLIM_INFINITY or hard >= limit_bytes:
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, hard))
    else:
        resource.setrlimit(resource.RLIMIT_AS, (min(soft, hard), hard))

    # Place clean directory first on sys.path (isolated mode -I excludes cwd/env)
    work_dir = os.path.abspath(args.work_dir)
    if work_dir not in sys.path:
        sys.path.insert(0, work_dir)
    os.chdir(work_dir)

    in_fd = args.in_fd
    out_fd = args.out_fd

    try:
        # Import pristine fixed modules BEFORE pipeline (which imports candidate caller/umi_filtering)
        import anchors
        import families

        orig_barcode_detector = anchors.BarcodeDetector
        orig_find_barcode_umi = anchors.BarcodeDetector.find_barcode_umi
        orig_umi_filter = families.UMIFilter
        orig_process_duplicates = families.UMIFilter._process_duplicates
        orig_read_assignment = families.ReadAssignment

        # Now import pipeline (which imports candidate caller & umi_filtering)
        import pipeline
        import caller
        import umi_filtering

        orig_stream_cls = pipeline.Stream
        orig_stream_init = pipeline.Stream.__init__
        orig_stream_push = pipeline.Stream.push

        # Verify candidate did not tamper with anchors/families during import
        if anchors.BarcodeDetector is not orig_barcode_detector:
            raise RuntimeError("anchors.BarcodeDetector was tampered with during import")
        if anchors.BarcodeDetector.find_barcode_umi is not orig_find_barcode_umi:
            raise RuntimeError("anchors.BarcodeDetector.find_barcode_umi was tampered with during import")
        if families.UMIFilter is not orig_umi_filter:
            raise RuntimeError("families.UMIFilter was tampered with during import")
        if families.UMIFilter._process_duplicates is not orig_process_duplicates:
            raise RuntimeError("families.UMIFilter._process_duplicates was tampered with during import")
        if families.ReadAssignment is not orig_read_assignment:
            raise RuntimeError("families.ReadAssignment was tampered with during import")

        # Verify proper inheritance
        if not (isinstance(caller.Caller, type) and issubclass(caller.Caller, orig_barcode_detector)
                and caller.Caller is not orig_barcode_detector):
            raise RuntimeError("caller.Caller must subclass anchors.BarcodeDetector")
        if not (isinstance(umi_filtering.Filter, type) and issubclass(umi_filtering.Filter, orig_umi_filter)
                and umi_filtering.Filter is not orig_umi_filter):
            raise RuntimeError("umi_filtering.Filter must subclass families.UMIFilter")

        def verify_integrity(stream_obj=None) -> None:
            if anchors.BarcodeDetector is not orig_barcode_detector:
                raise RuntimeError("anchors.BarcodeDetector was tampered with")
            if anchors.BarcodeDetector.find_barcode_umi is not orig_find_barcode_umi:
                raise RuntimeError("anchors.BarcodeDetector.find_barcode_umi was tampered with")
            if families.UMIFilter is not orig_umi_filter:
                raise RuntimeError("families.UMIFilter was tampered with")
            if families.UMIFilter._process_duplicates is not orig_process_duplicates:
                raise RuntimeError("families.UMIFilter._process_duplicates was tampered with")
            if families.ReadAssignment is not orig_read_assignment:
                raise RuntimeError("families.ReadAssignment was tampered with")
            if pipeline.Stream is not orig_stream_cls:
                raise RuntimeError("pipeline.Stream was tampered with")
            if pipeline.Stream.__init__ is not orig_stream_init:
                raise RuntimeError("pipeline.Stream.__init__ was tampered with")
            if pipeline.Stream.push is not orig_stream_push:
                raise RuntimeError("pipeline.Stream.push was tampered with")
            if stream_obj is not None:
                if not isinstance(stream_obj.detector, caller.Caller):
                    raise RuntimeError("stream.detector is not an instance of Caller")
                if not isinstance(stream_obj.reducer, umi_filtering.Filter):
                    raise RuntimeError("stream.reducer is not an instance of Filter")

        verify_integrity()
        _send_msg(out_fd, {"ok": True, "ready": True})
    except Exception as exc:
        _send_msg(out_fd, {
            "ok": False,
            "error": f"Worker init failed: {exc}",
            "traceback": traceback.format_exc(),
        })
        return 1

    stream = None
    while True:
        try:
            cmd = _recv_msg(in_fd)
        except EOFError:
            return 0
        except Exception as exc:
            _send_msg(out_fd, {"ok": False, "error": f"IPC recv error: {exc}"})
            return 1

        op = cmd.get("op")
        if op == "shutdown":
            _send_msg(out_fd, {"ok": True})
            return 0

        try:
            if op == "init_stream":
                verify_integrity()
                wl = cmd["whitelist"]
                sr = cmd["short_reads"]
                fs = cmd["fragment_starts"]
                check_immut = bool(cmd.get("check_immutability", False))
                if check_immut:
                    wl_snap = copy.deepcopy(wl)
                    sr_snap = copy.deepcopy(sr)
                    fs_snap = copy.deepcopy(fs)

                if fs is None:
                    stream = orig_stream_cls(wl, sr)
                else:
                    stream = orig_stream_cls(wl, sr, fs)
                verify_integrity(stream)

                if check_immut:
                    if wl != wl_snap or sr != sr_snap or fs != fs_snap:
                        raise RuntimeError("Candidate mutated inputs during Stream.__init__")

                _send_msg(out_fd, {"ok": True})

            elif op == "push_batch":
                if stream is None:
                    raise RuntimeError("push_batch called before init_stream")
                verify_integrity(stream)
                reads = cmd["reads"]
                check_immut = bool(cmd.get("check_immutability", False))
                if check_immut:
                    reads_snap = copy.deepcopy(reads)

                raw_out = orig_stream_push(stream, reads)
                verify_integrity(stream)

                if check_immut and reads != reads_snap:
                    raise RuntimeError("Candidate mutated reads during Stream.push")

                # Validate exact built-in Python types before pickling back
                validated = []
                for item in raw_out:
                    if not (isinstance(item, tuple) and len(item) == 3):
                        raise RuntimeError("Stream.push emitted malformed tuple")
                    rep_id, key, member_ids = item
                    if type(rep_id) is not int:
                        raise RuntimeError(f"rep_id must be built-in int, got {type(rep_id)}")
                    if type(key) is not tuple or len(key) != 2:
                        raise RuntimeError("key must be built-in 2-tuple")
                    tag, umi = key
                    if type(tag) is not str or type(umi) is not str:
                        raise RuntimeError(
                            f"key elements must be built-in str, got ({type(tag)}, {type(umi)})"
                        )
                    if type(member_ids) is not list:
                        raise RuntimeError("member_ids must be list")
                    if any(type(m) is not int for m in member_ids):
                        raise RuntimeError("member_ids must contain built-in ints")
                    validated.append((rep_id, (tag, umi), member_ids))

                _send_msg(out_fd, {"ok": True, "out": validated})
            else:
                raise RuntimeError(f"Unknown op: {op}")

        except Exception as exc:
            _send_msg(out_fd, {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })


if __name__ == "__main__":
    raise SystemExit(main())
