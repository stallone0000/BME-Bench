"""Isolated worker process for causal batch-by-batch verification."""
import argparse
import os
import pickle
import resource
import socket
import struct
import sys
import traceback

AS_LIMIT_BYTES = 2688 * 1024 * 1024


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("IPC closed")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(sock):
    hdr = recv_exact(sock, 4)
    (length,) = struct.unpack("!I", hdr)
    data = recv_exact(sock, length)
    return pickle.loads(data)


def send_msg(sock, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!I", len(data)) + data)


def snapshot_hash(obj):
    return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--workdir", type=str, required=True)
    args = parser.parse_args()

    # Enforce address space limit from CONTRACT.md
    resource.setrlimit(resource.RLIMIT_AS, (AS_LIMIT_BYTES, AS_LIMIT_BYTES))

    # Isolate sys.path: clean workdir first, remove /tests and /workspace
    workdir = os.path.abspath(args.workdir)
    clean_path = [workdir]
    for p in sys.path:
        ap = os.path.abspath(p) if p else ""
        if ap in ("", workdir, "/tests", "/workspace") or ap.startswith("/tests/") or ap.startswith("/workspace/"):
            continue
        clean_path.append(p)
    sys.path[:] = clean_path
    os.chdir(workdir)

    # Redirect stdin/stdout to /dev/null so candidate print/IO cannot corrupt IPC
    devnull_r = os.open(os.devnull, os.O_RDONLY)
    devnull_w = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_r, 0)
    os.dup2(devnull_w, 1)
    os.close(devnull_r)
    os.close(devnull_w)

    sock = socket.fromfd(args.fd, socket.AF_UNIX, socket.SOCK_STREAM)
    os.close(args.fd)

    try:
        # Import pristine fixed modules first and record original function objects
        import anchors
        import families
        import pipeline

        orig_find = anchors.BarcodeDetector.find_barcode_umi
        orig_proc = families.UMIFilter._process_duplicates
        orig_stream_cls = pipeline.Stream
        orig_stream_init = pipeline.Stream.__init__
        orig_stream_push = pipeline.Stream.push
        orig_detector_cls = anchors.BarcodeDetector
        orig_filter_cls = families.UMIFilter

        import caller
        import umi_filtering

        # Verify inheritance & zero monkeypatching after importing candidate modules
        def check_integrity():
            if not hasattr(caller, "Caller") or not isinstance(caller.Caller, type):
                return "caller.Caller class missing"
            if not hasattr(umi_filtering, "Filter") or not isinstance(umi_filtering.Filter, type):
                return "umi_filtering.Filter class missing"
            if not issubclass(caller.Caller, orig_detector_cls):
                return "caller.Caller must inherit from anchors.BarcodeDetector"
            if not issubclass(umi_filtering.Filter, orig_filter_cls):
                return "umi_filtering.Filter must inherit from families.UMIFilter"
            if anchors.BarcodeDetector is not orig_detector_cls:
                return "anchors.BarcodeDetector was replaced"
            if families.UMIFilter is not orig_filter_cls:
                return "families.UMIFilter was replaced"
            if anchors.BarcodeDetector.find_barcode_umi is not orig_find:
                return "anchors.BarcodeDetector.find_barcode_umi was monkeypatched"
            if families.UMIFilter._process_duplicates is not orig_proc:
                return "families.UMIFilter._process_duplicates was monkeypatched"
            if pipeline.Stream is not orig_stream_cls:
                return "pipeline.Stream was replaced"
            if pipeline.Stream.__init__ is not orig_stream_init:
                return "pipeline.Stream.__init__ was monkeypatched"
            if pipeline.Stream.push is not orig_stream_push:
                return "pipeline.Stream.push was monkeypatched"
            if pipeline.Caller is not caller.Caller:
                return "pipeline.Caller mismatch"
            if pipeline.Filter is not umi_filtering.Filter:
                return "pipeline.Filter mismatch"
            # Ensure candidate didn't override fixed base dispatch methods directly
            if "find_barcode_umi" in caller.Caller.__dict__:
                return "caller.Caller illegally overrode find_barcode_umi"
            if "_process_duplicates" in umi_filtering.Filter.__dict__:
                return "umi_filtering.Filter illegally overrode _process_duplicates"
            return None

        err = check_integrity()
        if err is not None:
            send_msg(sock, {"ok": False, "error": f"INTEGRITY: {err}"})
            return

        # Verify clean workdir files baseline
        initial_entries = sorted(os.listdir(workdir))
        send_msg(sock, {"ok": True, "ready": True})

        stream = None
        stream_inputs_snap = None
        check_immut = False

        while True:
            msg = recv_msg(sock)
            cmd = msg.get("cmd")

            if cmd == "SHUTDOWN":
                final_entries = sorted(os.listdir(workdir))
                wrote_files = (final_entries != initial_entries)
                send_msg(sock, {"ok": True, "wrote_files": wrote_files, "extra": [x for x in final_entries if x not in initial_entries]})
                break

            elif cmd == "INIT_STREAM":
                wl = msg["whitelist"]
                sr = msg["short_reads"]
                fs = msg["fragment_starts"]
                check_immut = bool(msg.get("check_immut", False))
                if check_immut:
                    stream_inputs_snap = (snapshot_hash(wl), snapshot_hash(sr), snapshot_hash(fs))
                    stream_inputs_ref = (wl, sr, fs)
                else:
                    stream_inputs_snap = None
                    stream_inputs_ref = None

                if fs is None and msg.get("omit_third_arg", False):
                    stream = pipeline.Stream(wl, sr)
                else:
                    stream = pipeline.Stream(wl, sr, fs)

                if not isinstance(stream.detector, orig_detector_cls) or not isinstance(stream.reducer, orig_filter_cls):
                    send_msg(sock, {"ok": False, "error": "INTEGRITY: Stream did not instantiate base subclasses"})
                    return
                if not hasattr(stream.detector, "barcode_indexer") or not hasattr(stream.reducer, "duplicated_molecule_counts"):
                    send_msg(sock, {"ok": False, "error": "INTEGRITY: Base __init__ was not called"})
                    return

                err = check_integrity()
                if err is not None:
                    send_msg(sock, {"ok": False, "error": f"INTEGRITY: {err}"})
                    return

                if check_immut:
                    after = (snapshot_hash(stream_inputs_ref[0]), snapshot_hash(stream_inputs_ref[1]), snapshot_hash(stream_inputs_ref[2]))
                    if after != stream_inputs_snap:
                        send_msg(sock, {"ok": False, "error": "IMMUTABILITY: Stream.__init__ mutated input containers"})
                        return

                send_msg(sock, {"ok": True})

            elif cmd == "PUSH_BATCH":
                reads = msg["reads"]
                if check_immut:
                    reads_snap = snapshot_hash(reads)

                out = stream.push(reads)

                err = check_integrity()
                if err is not None:
                    send_msg(sock, {"ok": False, "error": f"INTEGRITY: {err}"})
                    return

                if check_immut:
                    if snapshot_hash(reads) != reads_snap:
                        send_msg(sock, {"ok": False, "error": "IMMUTABILITY: push() mutated batch reads"})
                        return
                    after = (snapshot_hash(stream_inputs_ref[0]), snapshot_hash(stream_inputs_ref[1]), snapshot_hash(stream_inputs_ref[2]))
                    if after != stream_inputs_snap:
                        send_msg(sock, {"ok": False, "error": "IMMUTABILITY: push() mutated stream inputs"})
                        return

                # Verify upstream UMIFilter reducer accounting actually ran
                total_emitted_fams = sum(stream.reducer.duplicated_molecule_counts.values())
                send_msg(sock, {"ok": True, "out": out, "reducer_fams": total_emitted_fams})

            else:
                send_msg(sock, {"ok": False, "error": f"Unknown command: {cmd}"})
                return

    except Exception as exc:
        try:
            send_msg(sock, {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()})
        except Exception:
            pass
    finally:
        try:
            sock.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
