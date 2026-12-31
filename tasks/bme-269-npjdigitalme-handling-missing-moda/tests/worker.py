"""Candidate worker.  Runs unprivileged; speaks a length-prefixed protocol on private fds."""
import io, json, os, struct, sys, traceback, hashlib

chan_in = os.dup(0)
chan_out = os.dup(1)
dn = os.open(os.devnull, os.O_RDONLY)
os.dup2(dn, 0)
os.dup2(2, 1)
WS = sys.argv[1]
sys.path.insert(0, WS)
os.chdir(WS)

import numpy as np


def _read_exact(n):
    buf = b""
    while len(buf) < n:
        c = os.read(chan_in, n - len(buf))
        if not c:
            raise EOFError
        buf += c
    return buf


def recv():
    hl = struct.unpack("<Q", _read_exact(8))[0]
    hdr = json.loads(_read_exact(hl).decode())
    arrs = []
    for shp in hdr.get("arrays", []):
        nb = 8 * int(np.prod(shp))
        a = np.frombuffer(bytearray(_read_exact(nb)), dtype="<f8").reshape(shp)
        a = np.ascontiguousarray(a, dtype=np.float64)
        a.flags.writeable = False
        arrs.append(a)
    return hdr, arrs


def send(hdr, arrs=()):
    hdr = dict(hdr); hdr["arrays"] = [list(a.shape) for a in arrs]
    hb = json.dumps(hdr).encode()
    os.write(chan_out, struct.pack("<Q", len(hb)) + hb)
    for a in arrs:
        b = np.ascontiguousarray(a, dtype="<f8").tobytes()
        mv = memoryview(b)
        while len(mv):
            k = os.write(chan_out, mv)
            mv = mv[k:]


def digest(arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def err(e):
    return {"ok": False, "err": (type(e).__name__ + ": " + str(e))[:400],
            "tb": traceback.format_exc()[-1500:]}


try:
    import survival
    info = {"ok": True, "joint": hasattr(survival, "restore_joint"),
            "single": hasattr(survival, "restore"), "cox": hasattr(survival, "CoxLoss")}
except BaseException as e:  # noqa
    info = err(e)
send(info)
if not info.get("ok"):
    sys.exit(0)

while True:
    try:
        hdr, arrs = recv()
    except EOFError:
        break
    op = hdr["op"]
    if op == "quit":
        send({"ok": True})
        break
    try:
        if op == "restore":
            c, l, x = arrs
            d0 = digest(arrs)
            if hasattr(survival, "restore_joint"):
                y = survival.restore_joint(c, l, x)
            else:
                outs = []
                for m in range(3):
                    cm = np.ascontiguousarray(c[:, m]).copy(); cm.flags.writeable = False
                    lm = np.ascontiguousarray(l[:, m]).copy(); lm.flags.writeable = False
                    xm = np.ascontiguousarray(x[:, m]).copy(); xm.flags.writeable = False
                    o = survival.restore(cm, lm, xm)
                    if not (isinstance(o, np.ndarray) and o.dtype == np.float64 and o.shape == xm.shape):
                        raise TypeError("restore must return float64 ndarray of the slice shape")
                    outs.append(o)
                y = np.stack(outs, 1)
            if not isinstance(y, np.ndarray) or y.dtype != np.float64:
                raise TypeError("output must be a float64 numpy.ndarray")
            if y.shape != x.shape:
                raise ValueError("output shape %r != %r" % (y.shape, x.shape))
            preserved = digest(arrs) == d0
            send({"ok": True, "preserved": preserved}, [y])
        elif op == "calibrate":
            s, lab = arrs
            d0 = digest(arrs)
            out = survival.CoxLoss().calibrate(s, lab)
            if not isinstance(out, (tuple, list)) or len(out) != 2:
                raise TypeError("calibrate must return a tuple or list (b, h)")
            b, h = out
            if np.ndim(b) != 0:
                raise TypeError("b must be a scalar")
            bb = complex(np.asarray(b).item()) if np.iscomplexobj(b) else None
            if bb is not None:
                raise TypeError("b must be real")
            b = float(np.asarray(b, dtype=np.float64))
            ha = np.asarray(h)
            if np.iscomplexobj(ha) or ha.shape != (3,):
                raise TypeError("h must be a real vector of shape (3,)")
            ha = ha.astype(np.float64)
            send({"ok": True, "b": repr(b), "h": [repr(float(v)) for v in ha],
                  "preserved": digest(arrs) == d0})
        elif op == "loss":
            import torch
            s, lab = arrs
            mod = survival.CoxLoss()
            res = {"ok": True, "module": isinstance(mod, torch.nn.Module)}
            for name in ("forward", "neg_par_log_likelihood"):
                pt = torch.tensor(np.array(s), dtype=torch.float64)
                lt = torch.tensor(np.array(lab), dtype=torch.float64)
                v = mod(pt, lt) if name == "forward" else mod.neg_par_log_likelihood(pt, lt)
                if not isinstance(v, torch.Tensor):
                    raise TypeError(name + " must return a torch tensor")
                res[name] = {"numel": int(v.numel()),
                             "value": repr(float(v.detach().reshape(-1)[0])) if v.numel() else "nan"}
            send(res)
        else:
            send({"ok": False, "err": "unknown op"})
    except BaseException as e:  # noqa
        send(err(e))
sys.exit(0)
