"""Grader driver: runs inside the isolated candidate copy, one process, one encoder."""
import os
import sys
import time

import numpy as np

KEYS = ("ed", "fields", "bank", "mean", "scale", "bpm", "times",
        "xyz", "phase", "axes", "period")


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    real_out = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    src = os.path.dirname(os.path.abspath(__file__))
    os.chdir(src)
    sys.path.insert(0, src)
    data = np.load(inp, allow_pickle=False)
    order = np.asarray(data["order"], dtype=np.int64)
    n = len(order)
    zs = np.full((n, 2, 8, 3), np.nan)
    cs = np.full((n, 6, 2), np.nan)
    status = np.zeros(n, dtype=np.int64)  # 0 ok, 1 exception, 2 bad type/shape, 3 non-finite, 4 init
    secs = np.zeros(n)
    try:
        import modules
        enc = modules.PosteriorEncoder()
    except BaseException as ex:  # noqa: BLE001
        sys.stderr.write("init failure: %r\n" % (ex,))
        status[:] = 4
        enc = None
    if enc is not None:
        for k, cid in enumerate(order):
            case = {key: np.array(data["c%d_%s" % (cid, key)], dtype=np.float64, copy=True)
                    for key in KEYS}
            t0 = time.perf_counter()
            try:
                out = enc(case)
                ok = (isinstance(out, tuple) and len(out) == 2 and
                      all(isinstance(x, np.ndarray) for x in out))
                if ok:
                    z, c = out
                    ok = (np.issubdtype(z.dtype, np.floating) and np.issubdtype(c.dtype, np.floating)
                          and z.shape == (2, 8, 3) and c.shape == (6, 2))
                if not ok:
                    status[k] = 2
                else:
                    z = np.array(z, dtype=np.float64, copy=True)
                    c = np.array(c, dtype=np.float64, copy=True)
                    if not (np.isfinite(z).all() and np.isfinite(c).all()):
                        status[k] = 3
                    zs[k] = z
                    cs[k] = c
            except BaseException as ex:  # noqa: BLE001
                status[k] = 1
                if (status == 1).sum() <= 3:
                    sys.stderr.write("case %d exception: %r\n" % (cid, ex))
            secs[k] = time.perf_counter() - t0
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with open(outp, "wb") as fh:
        np.savez(fh, order=order, z=zs, c=cs, status=status, secs=secs, rss_kb=np.array(rss))
    os.write(real_out, b"DONE\n")


if __name__ == "__main__":
    main()
