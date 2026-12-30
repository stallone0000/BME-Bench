"""Isolated persistent worker process for evaluating candidate pipeline."""
import argparse
import contextlib
import io
import os
import pickle
import resource
import struct
import sys
import traceback

import numpy as np

EXPECTED_STATES = np.array(
    [[1, 0], [1, 1], [2, 0], [2, 1], [3, 0], [2, 2], [3, 1]],
    dtype=np.int64,
)


def _read_exact(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("unexpected EOF on worker pipe")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(fd: int):
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack("!Q", hdr)
    payload = _read_exact(fd, length)
    return pickle.loads(payload)


def _send_msg(fd: int, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("short write on worker pipe")
        sent += n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission-dir", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--cmd-fd", type=int, required=True)
    parser.add_argument("--res-fd", type=int, required=True)
    args = parser.parse_args()

    # Load ONLY from the clean submission directory
    sys.path.insert(0, args.submission_dir)
    os.chdir(args.work_dir)

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            import pipeline
            import preprocessing as pre
            import postprocessing as post
    except Exception as exc:
        _send_msg(args.res_fd, {
            "ok": False,
            "error": f"import error: {exc}",
            "traceback": traceback.format_exc(),
        })
        return

    # Snapshot supplied immutable references & bytecode to detect monkey-patching
    orig_refs = {
        "pipeline.call": (pipeline.call, pipeline.call.__code__),
        "pre.prep_input_table": (pre.prep_input_table, pre.prep_input_table.__code__),
        "post.pairsum": (post.pairsum, post.pairsum.__code__),
        "post.infer_ploidy": (post.infer_ploidy, post.infer_ploidy.__code__),
        "post.merge_adjacent_bins": (post.merge_adjacent_bins, post.merge_adjacent_bins.__code__),
    }

    def check_integrity():
        errors = []
        cur = {
            "pipeline.call": pipeline.call,
            "pre.prep_input_table": pre.prep_input_table,
            "post.pairsum": post.pairsum,
            "post.infer_ploidy": post.infer_ploidy,
            "post.merge_adjacent_bins": post.merge_adjacent_bins,
        }
        for name, fn in cur.items():
            orig_fn, orig_code = orig_refs[name]
            if fn is not orig_fn or getattr(fn, "__code__", None) is not orig_code:
                errors.append(f"monkey-patched supplied function: {name}")
        if not (
            isinstance(post.STATES, np.ndarray)
            and post.STATES.shape == EXPECTED_STATES.shape
            and np.array_equal(post.STATES, EXPECTED_STATES)
        ):
            errors.append("modified postprocessing.STATES")
        if os.listdir(args.work_dir):
            errors.append(f"unexpected files created in work dir: {os.listdir(args.work_dir)}")
        return errors

    _send_msg(args.res_fd, {"ok": True, "init_errors": check_integrity()})

    while True:
        try:
            msg = _recv_msg(args.cmd_fd)
        except EOFError:
            break

        cmd = msg.get("cmd")
        if cmd == "shutdown":
            _send_msg(args.res_fd, {"ok": True})
            break

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                if cmd == "call":
                    out = pipeline.call(msg["data"])
                    errs = check_integrity()
                    _send_msg(args.res_fd, {"ok": True, "result": out, "integrity_errors": errs})
                elif cmd == "evidence":
                    data = msg["data"]
                    qc = {k: data[k].copy() for k in ("sigma", "precision", "error", "group")}
                    ll = pre.evidence(pre.prep_input_table(data), qc, post.STATES.copy())
                    errs = check_integrity()
                    _send_msg(args.res_fd, {"ok": True, "result": ll, "integrity_errors": errs})
                elif cmd == "infer_ploidy":
                    out = post.infer_ploidy(msg["ll"].copy(), msg["group"].copy())
                    runs = post.merge_adjacent_bins(out)
                    errs = check_integrity()
                    _send_msg(args.res_fd, {"ok": True, "result": runs, "integrity_errors": errs})
                elif cmd == "segment":
                    out = post.segment(msg["prob"].copy(), msg["group"].copy(), post.STATES.copy())
                    errs = check_integrity()
                    _send_msg(args.res_fd, {"ok": True, "result": out, "integrity_errors": errs})
                elif cmd == "rusage":
                    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                    errs = check_integrity()
                    _send_msg(args.res_fd, {"ok": True, "rss_kib": rss_kib, "integrity_errors": errs})
                else:
                    _send_msg(args.res_fd, {"ok": False, "error": f"unknown cmd: {cmd}"})
        except Exception as exc:
            _send_msg(args.res_fd, {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })


if __name__ == "__main__":
    main()
