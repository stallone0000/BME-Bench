"""Unprivileged candidate runner.  Executed in a fresh process per job.

usage: worker.py <job_dir> <workspace>
Reads job_dir/in.npz, writes job_dir/out.npz.  Never sees any latent truth.
"""
import os
import sys
import time
import hashlib
import traceback

job, ws = sys.argv[1], sys.argv[2]
os.chdir(ws)
sys.path.insert(0, ws)
import numpy as np  # noqa: E402

out = {}


def digest(d):
    h = hashlib.sha256()
    for k in sorted(d):
        a = np.ascontiguousarray(d[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


try:
    with np.load(os.path.join(job, "in.npz")) as f:
        inp = {k: np.array(f[k]) for k in f.files}
    mode = str(inp.pop("__mode__"))
    if mode == "calibrate":
        scans = {k: inp[k].copy() for k in ("times", "initial", "mean", "modes", "data",
                                             "sigma", "design", "period")}
        before = digest(scans)
        import td_mechHyp
        t0 = time.time()
        Z = td_mechHyp.MisfitTD(scans).calibrate()
        out["calib_sec"] = np.float64(time.time() - t0)
        out["mutated"] = np.int64(digest(scans) != before)
        Z = np.asarray(Z)
        out["Z_dtype"] = np.array(str(Z.dtype))
        out["Z"] = np.array(Z, dtype=np.float64) if Z.dtype.kind in "fiu" else np.zeros(0)
        if Z.ndim == 2 and Z.shape[1] == 33 and np.isfinite(out["Z"]).all() \
                and str(inp.get("__predict__", "1")) == "1":
            Zc = out["Z"]
            for name, fin, sl in (("pred_small", False, slice(0, 16)), ("pred_finite", True, slice(16, 32))):
                fields = inp["mean"] + np.einsum("bcek,bk->bce", inp["modes"], Zc[:, sl])
                P = td_mechHyp.predict(inp["initial"].copy(), inp["times"].copy(), fields, fin)
                P = np.asarray(P)
                out[name + "_dtype"] = np.array(str(P.dtype))
                out[name] = np.array(P, dtype=np.float64) if P.dtype.kind in "fiu" else np.zeros(0)
    elif mode == "transport":
        import mech_hyper
        res = []
        k = 0
        while "u_old_%d" % k in inp:
            g = lambda n: inp["%s_%d" % (n, k)]
            fin = bool(g("finite"))
            # small strain branch: scalar identity entries exactly as solve_mechanics returns them
            Fp = tuple(g("F")[i] for i in range(4)) if fin else (1.0, 0.0, 0.0, 1.0)
            Pt = tuple(g("P")[i] for i in range(5))
            state = (g("disp"), Pt, g("J"), g("p"), Fp)
            q = mech_hyper.physics(g("u_old").copy(), state, g("logD").copy(), g("logG").copy(),
                                   float(g("dt")))
            q = np.asarray(q)
            out["q_%d" % k] = np.array(q, dtype=np.float64) if q.dtype.kind in "fiu" else np.zeros(0)
            out["q_dtype_%d" % k] = np.array(str(q.dtype))
            k += 1
    out["status"] = np.array("ok")
except BaseException:
    out["status"] = np.array("error")
    out["trace"] = np.array(traceback.format_exc()[-4000:])

np.savez(os.path.join(job, "out.npz"), **out)
