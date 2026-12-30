"""Isolated persistent inference worker for spatial long-read verification."""
import os
import pickle
import resource
import struct
import sys
import traceback


def read_exact(fd: int, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            raise EOFError("IPC pipe closed")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def recv_msg(fd: int):
    hdr = read_exact(fd, 8)
    (length,) = struct.unpack("!Q", hdr)
    payload = read_exact(fd, length)
    return pickle.loads(payload)


def send_msg(fd: int, obj) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    total = len(view)
    while sent < total:
        n = os.write(fd, view[sent:])
        sent += n


def main():
    clean_dir = sys.argv[1]
    req_fd = int(sys.argv[2])
    resp_fd = int(sys.argv[3])

    # Remove script directory (/tests) from sys.path so candidate cannot import grader modules
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path = [p for p in sys.path if os.path.abspath(p) != script_dir]
    sys.path.insert(0, clean_dir)
    os.chdir(clean_dir)

    # Enforce 2688 MiB address space limit per CONTRACT.md
    mem_limit = 2688 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (mem_limit, mem_limit))

    try:
        # Import immutable fixed modules FIRST to snapshot original methods
        import anchors
        import families

        orig_find = anchors.BarcodeDetector.find_barcode_umi
        orig_proc_dup = families.UMIFilter._process_duplicates
        orig_bd_init = anchors.BarcodeDetector.__init__
        orig_uf_init = families.UMIFilter.__init__

        # Import candidate modules and fixed pipeline
        import caller
        import umi_filtering
        import pipeline

        # Anti-bypass & inheritance checks per CONTRACT.md
        if not hasattr(caller, "Caller") or not isinstance(caller.Caller, type):
            raise RuntimeError("ANTI_BYPASS: caller.Caller class missing")
        if not issubclass(caller.Caller, anchors.BarcodeDetector):
            raise RuntimeError("ANTI_BYPASS: caller.Caller does not inherit from anchors.BarcodeDetector")
        if not hasattr(umi_filtering, "Filter") or not isinstance(umi_filtering.Filter, type):
            raise RuntimeError("ANTI_BYPASS: umi_filtering.Filter class missing")
        if not issubclass(umi_filtering.Filter, families.UMIFilter):
            raise RuntimeError("ANTI_BYPASS: umi_filtering.Filter does not inherit from families.UMIFilter")

        if anchors.BarcodeDetector.find_barcode_umi is not orig_find:
            raise RuntimeError("ANTI_BYPASS: BarcodeDetector.find_barcode_umi was monkey-patched")
        if caller.Caller.find_barcode_umi is not orig_find:
            raise RuntimeError("ANTI_BYPASS: Caller overrode fixed BarcodeDetector.find_barcode_umi")
        if families.UMIFilter._process_duplicates is not orig_proc_dup:
            raise RuntimeError("ANTI_BYPASS: UMIFilter._process_duplicates was monkey-patched")
        if umi_filtering.Filter._process_duplicates is not orig_proc_dup:
            raise RuntimeError("ANTI_BYPASS: Filter overrode fixed UMIFilter._process_duplicates")
        if anchors.BarcodeDetector.__init__ is not orig_bd_init:
            raise RuntimeError("ANTI_BYPASS: BarcodeDetector.__init__ was monkey-patched")
        if families.UMIFilter.__init__ is not orig_uf_init:
            raise RuntimeError("ANTI_BYPASS: UMIFilter.__init__ was monkey-patched")

        # Verify base initialization is retained on a minimal probe
        probe_det = caller.Caller(["ACGTACGTACGTAC"])
        if not hasattr(probe_det, "barcode_indexer") or not hasattr(probe_det, "linker_indexer"):
            raise RuntimeError("ANTI_BYPASS: Caller did not retain BarcodeDetector.__init__")
        probe_red = umi_filtering.Filter()
        if not hasattr(probe_red, "duplicated_molecule_counts"):
            raise RuntimeError("ANTI_BYPASS: Filter did not retain UMIFilter.__init__")

        send_msg(resp_fd, {"status": "ready"})
    except Exception as e:
        send_msg(resp_fd, {
            "status": "init_error",
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(),
        })
        return

    # Persistent panel loop
    while True:
        try:
            req = recv_msg(req_fd)
        except EOFError:
            break
        if req is None or req.get("cmd") == "quit":
            break
        try:
            if req["cmd"] == "begin":
                stream = pipeline.Stream(req["whitelist"], req["catalog"])
            out = stream.push(req["reads"])
            # Re-verify no runtime monkey-patching occurred during execution
            if (caller.Caller.find_barcode_umi is not orig_find
                    or umi_filtering.Filter._process_duplicates is not orig_proc_dup
                    or anchors.BarcodeDetector.__init__ is not orig_bd_init
                    or families.UMIFilter.__init__ is not orig_uf_init
                    or anchors.BarcodeDetector.find_barcode_umi is not orig_find
                    or families.UMIFilter._process_duplicates is not orig_proc_dup):
                raise RuntimeError("ANTI_BYPASS: runtime monkey-patch detected")
            send_msg(resp_fd, {"status": "ok", "output": out})
        except Exception as e:
            send_msg(resp_fd, {
                "status": "error",
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(),
            })


if __name__ == "__main__":
    main()
