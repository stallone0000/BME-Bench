"""Persistent isolated worker executing wrist.pipeline.process across independent cases.

Verifies module resolution, captures stdout pollution, and reports peak RSS.
"""
from __future__ import annotations

import io
import json
import os
import resource
import sys
import traceback
import numpy as np


def main() -> int:
    # Private IPC file descriptor passed on argv[1]
    ipc_out_fd = int(sys.argv[1])
    ipc_out = os.fdopen(ipc_out_fd, "w", buffering=1)

    # Ensure /workspace is the ONLY project path prepended
    sys.path.insert(0, "/workspace")

    # Redirect sys.stdout during import and execution to detect stdout pollution
    captured_out = io.StringIO()
    orig_stdout = sys.stdout
    sys.stdout = captured_out
    try:
        import wrist
        import wrist.pipeline as w_pipe
        import wrist.calibration as w_cal
        import wrist.resampling as w_res
    except Exception as exc:
        sys.stdout = orig_stdout
        ipc_out.write(json.dumps({
            "ok": False,
            "stage": "import",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }) + "\n")
        return 1
    finally:
        sys.stdout = orig_stdout

    import_stdout = captured_out.getvalue()
    paths = {
        "pipeline": os.path.realpath(getattr(w_pipe, "__file__", "")),
        "calibration": os.path.realpath(getattr(w_cal, "__file__", "")),
        "resampling": os.path.realpath(getattr(w_res, "__file__", "")),
    }
    ipc_out.write(json.dumps({
        "ok": True,
        "stage": "ready",
        "paths": paths,
        "import_stdout": import_stdout,
    }) + "\n")

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            ipc_out.write(json.dumps({"ok": True, "stage": "quit", "max_rss_kb": rss_kb}) + "\n")
            break

        in_path = req["in_path"]
        out_path = req["out_path"]
        data = np.load(in_path)
        epochs = np.array(data["epochs"], dtype=np.float64, copy=True)
        time = np.array(data["time"], dtype=np.float64, copy=True)
        xyz = np.array(data["xyz"], dtype=np.float64, copy=True)
        temp = np.array(data["temp"], dtype=np.float64, copy=True)
        bed = np.array(data["bed"], dtype=np.float64, copy=True)
        data.close()

        buf = io.StringIO()
        sys.stdout = buf
        try:
            correction, trace = w_pipe.process(epochs, time, xyz, temp, bed)
        except Exception as exc:
            sys.stdout = orig_stdout
            ipc_out.write(json.dumps({
                "ok": False,
                "stage": "process",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "stdout": buf.getvalue(),
            }) + "\n")
            continue
        finally:
            sys.stdout = orig_stdout

        stdout_text = buf.getvalue()
        np.savez(out_path, correction=correction, trace=trace)
        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ipc_out.write(json.dumps({
            "ok": True,
            "stage": "process",
            "stdout": stdout_text,
            "max_rss_kb": rss_kb,
            "corr_dtype": str(np.asarray(correction).dtype),
            "trace_dtype": str(np.asarray(trace).dtype),
        }) + "\n")

    ipc_out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
