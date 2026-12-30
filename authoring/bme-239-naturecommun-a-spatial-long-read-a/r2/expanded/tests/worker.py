"""Isolated inference worker enforcing CONTRACT.md execution, RLIMIT_AS, causal IPC, and anti-bypass."""
import os
import pickle
import resource
import struct
import sys


def _read_exact(rfile, n):
    chunks = []
    rem = n
    while rem > 0:
        chunk = rfile.read(rem)
        if not chunk:
            return None
        chunks.append(chunk)
        rem -= len(chunk)
    return b"".join(chunks)


def _recv_msg(rfile):
    hdr = _read_exact(rfile, 4)
    if hdr is None:
        return None
    (length,) = struct.unpack("!I", hdr)
    data = _read_exact(rfile, length)
    if data is None:
        return None
    return pickle.loads(data)


def _send_msg(wfile, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    buf = struct.pack("!I", len(payload)) + payload
    mv = memoryview(buf)
    sent = 0
    while sent < len(buf):
        n = wfile.write(mv[sent:])
        if n is None or n == 0:
            raise BrokenPipeError("short write on IPC pipe")
        sent += n
    wfile.flush()


def main():
    clean_dir = sys.argv[1]
    in_fd = int(sys.argv[2])
    out_fd = int(sys.argv[3])

    # Enforce 2688 MiB address space limit per CONTRACT.md
    mem_limit = 2688 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (mem_limit, mem_limit))

    # Prepend clean directory first on sys.path (isolated mode python3 -I)
    sys.path.insert(0, clean_dir)
    os.chdir(clean_dir)

    rfile = os.fdopen(in_fd, "rb", buffering=0)
    wfile = os.fdopen(out_fd, "wb", buffering=0)

    # Snapshot canonical fixed modules BEFORE importing candidate modules
    import anchors
    import families
    orig_refs = {
        "KmerIndexer": anchors.KmerIndexer,
        "find_polyt_start": anchors.find_polyt_start,
        "reverese_complement": anchors.reverese_complement,
        "align_pattern_ssw": anchors.align_pattern_ssw,
        "detect_exact_positions": anchors.detect_exact_positions,
        "BarcodeDetector": anchors.BarcodeDetector,
        "find_barcode_umi": anchors.BarcodeDetector.find_barcode_umi,
        "ReadAssignment": families.ReadAssignment,
        "UMIFilter": families.UMIFilter,
        "_process_duplicates": families.UMIFilter._process_duplicates,
    }

    current_stream = None
    pipeline_mod = None
    caller_mod = None
    filter_mod = None

    while True:
        msg = _recv_msg(rfile)
        if msg is None:
            break
        cmd = msg[0]
        try:
            if cmd == "check_integrity":
                import caller as _caller
                import umi_filtering as _uf
                import pipeline as _pipe
                caller_mod = _caller
                filter_mod = _uf
                pipeline_mod = _pipe

                # Verify candidate did not tamper with fixed modules or override fixed dispatch
                if (
                    anchors.KmerIndexer is not orig_refs["KmerIndexer"]
                    or anchors.find_polyt_start is not orig_refs["find_polyt_start"]
                    or anchors.reverese_complement is not orig_refs["reverese_complement"]
                    or anchors.align_pattern_ssw is not orig_refs["align_pattern_ssw"]
                    or anchors.detect_exact_positions is not orig_refs["detect_exact_positions"]
                    or anchors.BarcodeDetector is not orig_refs["BarcodeDetector"]
                    or anchors.BarcodeDetector.find_barcode_umi is not orig_refs["find_barcode_umi"]
                    or families.ReadAssignment is not orig_refs["ReadAssignment"]
                    or families.UMIFilter is not orig_refs["UMIFilter"]
                    or families.UMIFilter._process_duplicates is not orig_refs["_process_duplicates"]
                ):
                    _send_msg(wfile, ("err", "FIXED_MODULE_TAMPERED"))
                    continue

                Caller = getattr(caller_mod, "Caller", None)
                Filter = getattr(filter_mod, "Filter", None)
                if Caller is None or not isinstance(Caller, type) or not issubclass(Caller, anchors.BarcodeDetector):
                    _send_msg(wfile, ("err", "CALLER_MUST_INHERIT_BARCODEDETECTOR"))
                    continue
                if Caller.find_barcode_umi is not orig_refs["find_barcode_umi"]:
                    _send_msg(wfile, ("err", "CALLER_OVERRIDED_FIND_BARCODE_UMI"))
                    continue
                if Filter is None or not isinstance(Filter, type) or not issubclass(Filter, families.UMIFilter):
                    _send_msg(wfile, ("err", "FILTER_MUST_INHERIT_UMIFILTER"))
                    continue
                if Filter._process_duplicates is not orig_refs["_process_duplicates"]:
                    _send_msg(wfile, ("err", "FILTER_OVERRIDED_PROCESS_DUPLICATES"))
                    continue

                _send_msg(wfile, ("ok", True))

            elif cmd == "new_stream":
                _, whitelist, short_reads, starts = msg
                current_stream = pipeline_mod.Stream(whitelist, short_reads, starts)
                # Confirm base initialization retained (e.g. barcode_indexer & duplicated_molecule_counts)
                if not hasattr(current_stream.detector, "barcode_indexer") or not hasattr(current_stream.reducer, "duplicated_molecule_counts"):
                    _send_msg(wfile, ("err", "BASE_INIT_NOT_CALLED"))
                    continue
                _send_msg(wfile, ("ok", True))

            elif cmd == "push":
                _, reads = msg
                out = current_stream.push(reads)
                # Verify strict built-in Python str types BEFORE pickle serialization
                if not isinstance(out, list):
                    _send_msg(wfile, ("err", "PUSH_RETURN_NOT_LIST"))
                    continue
                for item in out:
                    if not isinstance(item, tuple) or len(item) != 3:
                        _send_msg(wfile, ("err", "BAD_OUTPUT_ITEM_SHAPE"))
                        break
                    rep_id, key, members = item
                    if (
                        type(rep_id) is not int
                        or not isinstance(key, tuple)
                        or len(key) != 2
                        or type(key[0]) is not str
                        or type(key[1]) is not str
                        or not isinstance(members, list)
                    ):
                        _send_msg(wfile, ("err", "BAD_OUTPUT_TYPES"))
                        break
                else:
                    # Also re-check fixed module refs were not monkeypatched lazily during push()
                    if (
                        anchors.BarcodeDetector.find_barcode_umi is not orig_refs["find_barcode_umi"]
                        or families.UMIFilter._process_duplicates is not orig_refs["_process_duplicates"]
                    ):
                        _send_msg(wfile, ("err", "LAZY_MONKEYPATCH_DETECTED"))
                        continue
                    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    _send_msg(wfile, ("ok", out, rss_kb))

            elif cmd == "shutdown":
                _send_msg(wfile, ("ok", True))
                break
            else:
                _send_msg(wfile, ("err", f"UNKNOWN_CMD:{cmd}"))
        except Exception as exc:
            _send_msg(wfile, ("err", f"{type(exc).__name__}: {exc}"))


if __name__ == "__main__":
    main()
