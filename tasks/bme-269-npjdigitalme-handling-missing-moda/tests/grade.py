"""Role B hidden grader for the paired transfer audit."""
import hashlib, json, os, resource, select, shutil, struct, subprocess, sys, tempfile, time, traceback

T0 = time.monotonic()
HERE = os.path.dirname(os.path.abspath(__file__))
LOGDIR = "/logs/verifier"
WSRC = "/workspace"
WALL_LIMIT, GUARD, MEM_MIB = 550.0, 560.0, 3072.0
BACKBONE_SHA = "479925e05b0114283b69ddc81de9d6c90c94ae870fb923f85c88df0e79b1ce59"
LIMITS = {
    "pooled":        [0.05779, 0.16450, 0.11365, 0.01188, 0.02634],
    "referral":      [0.05429, 0.15450, 0.09530, 0.00956, 0.02276],
    "normalization": [0.05170, 0.14400, 0.08667, 0.01035, 0.02247],
    "contamination": [0.06439, 0.19400, 0.14775, 0.01495, 0.03200],
    "attrition":     [0.06098, 0.17700, 0.13009, 0.01281, 0.02796],
}
ENAMES = ["preserve", "repair", "focal", "survival", "withdrawal"]
MASTER = int(os.environ.get("BME269_B_MASTER", "0")) or 0x5A17_2690
CASES = []


def case(family, name, ok, **kw):
    CASES.append(dict(family=family, name=name, passed=bool(ok), **kw))
    return bool(ok)


def write_results(extra=None):
    os.makedirs(LOGDIR, exist_ok=True)
    fams = {}
    for c in CASES:
        f = fams.setdefault(c["family"], {"total": 0, "pass": 0, "fail": 0})
        f["total"] += 1; f["pass" if c["passed"] else "fail"] += 1
    n = len(CASES); p = sum(c["passed"] for c in CASES)
    reward = 1.0 if (n > 0 and p == n) else 0.0
    out = {"counts": {"total": n, "pass": p, "fail": n - p}, "families": fams,
           "cases": CASES, "reward": reward, "wall_sec": round(time.monotonic() - T0, 3)}
    if extra:
        out.update(extra)
    with open(os.path.join(LOGDIR, "results.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    with open(os.path.join(LOGDIR, "reward.txt"), "w") as fh:
        fh.write("%.1f\n" % reward)
    return reward


class Worker:
    def __init__(self, tmp):
        import numpy as np
        self.np = np
        self.tmp = tmp
        ws = os.path.join(tmp, "ws"); run = os.path.join(tmp, "run"); home = os.path.join(tmp, "home")
        shutil.copytree(WSRC, ws, symlinks=False, ignore=shutil.ignore_patterns("__pycache__"))
        os.makedirs(run); os.makedirs(home)
        shutil.copy(os.path.join(HERE, "worker.py"), os.path.join(run, "worker.py"))
        for d in (ws, run, home):
            for root, dirs, files in os.walk(d):
                for q in dirs + files:
                    try:
                        os.lchown(os.path.join(root, q), 65534, 65534)
                    except OSError:
                        pass
            os.chown(d, 65534, 65534)
        os.chmod(tmp, 0o711)
        self.errlog = open(os.path.join(tmp, "worker.stderr"), "wb")
        env = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
               "HOME": home, "TMPDIR": home, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
               "MKL_NUM_THREADS": "2", "TORCH_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
               "PYTHONDONTWRITEBYTECODE": "1", "MPLCONFIGDIR": home, "NUMBA_CACHE_DIR": home,
               "LANG": "C.UTF-8"}
        priv = os.geteuid() == 0 and shutil.which("setpriv") is not None
        cmd = ([shutil.which("setpriv"), "--reuid=65534", "--regid=65534", "--clear-groups"] if priv else [])
        cmd += [sys.executable, "-I", os.path.join(run, "worker.py"), ws]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.errlog, cwd=ws, env=env, close_fds=True)
        self.rfd = self.p.stdout.fileno(); self.wfd = self.p.stdin.fileno()

    def _read(self, n):
        buf = bytearray()
        while len(buf) < n:
            left = GUARD - (time.monotonic() - T0)
            if left <= 0:
                raise TimeoutError("verification guard exceeded")
            r, _, _ = select.select([self.rfd], [], [], min(left, 5.0))
            if not r:
                if self.p.poll() is not None:
                    raise EOFError("worker died (rc=%s)" % self.p.returncode)
                continue
            c = os.read(self.rfd, min(n - len(buf), 1 << 22))
            if not c:
                raise EOFError("worker closed channel (rc=%s)" % self.p.poll())
            buf += c
        return bytes(buf)

    def recv(self, max_arrays=1, expect=None):
        np = self.np
        hl = struct.unpack("<Q", self._read(8))[0]
        if hl > 1 << 20:
            raise ValueError("oversized header")
        hdr = json.loads(self._read(hl).decode())
        arrs = []
        shapes = hdr.get("arrays", [])
        if len(shapes) > max_arrays:
            raise ValueError("unexpected arrays")
        for shp in shapes:
            if expect is not None and tuple(shp) != tuple(expect):
                raise ValueError("bad output shape %r" % (shp,))
            n = int(np.prod(shp))
            if n > 10_000_000:
                raise ValueError("oversized array")
            arrs.append(np.frombuffer(self._read(8 * n), dtype="<f8").reshape(shp).astype(np.float64))
        return hdr, arrs

    def send(self, hdr, arrs=()):
        np = self.np
        hdr = dict(hdr); hdr["arrays"] = [list(a.shape) for a in arrs]
        hb = json.dumps(hdr).encode()
        data = struct.pack("<Q", len(hb)) + hb + b"".join(
            np.ascontiguousarray(a, dtype="<f8").tobytes() for a in arrs)
        mv = memoryview(data)
        while len(mv):
            left = GUARD - (time.monotonic() - T0)
            if left <= 0:
                raise TimeoutError("verification guard exceeded")
            _, w, _ = select.select([], [self.wfd], [], min(left, 5.0))
            if w:
                k = os.write(self.wfd, mv[: 1 << 20])
                mv = mv[k:]
            elif self.p.poll() is not None:
                raise EOFError("worker died")

    def kill(self):
        try:
            self.p.kill()
            self.p.wait(5)
        except Exception:
            pass


def main():
    import numpy as np
    sys.path.insert(0, HERE)
    import torch
    torch.set_num_threads(2)
    from backbone_ref import MultimodalSurvivalLearner
    import gen, scoring
    try:
        os.chmod(HERE, 0o700)
    except OSError:
        pass
    net = MultimodalSurvivalLearner()
    score_fn = net.scores
    extra = {}

    # ---------------- integrity ----------------
    bpath = os.path.join(WSRC, "backbone.py")
    bsha = hashlib.sha256(open(bpath, "rb").read()).hexdigest() if os.path.isfile(bpath) else None
    refsha = hashlib.sha256(open(os.path.join(HERE, "backbone_ref.py"), "rb").read()).hexdigest()
    case("integrity", "backbone_byte_identical", bsha == BACKBONE_SHA == refsha, sha=bsha)
    case("integrity", "survival_module_present", os.path.isfile(os.path.join(WSRC, "survival.py")))
    if not all(c["passed"] for c in CASES):
        return extra

    tmp = tempfile.mkdtemp(prefix="bmeg_")
    os.chmod(tmp, 0o711)
    wk = None
    try:
        wk = Worker(tmp)
        hdr, _ = wk.recv(0)
        ok = case("interface", "module_import", hdr.get("ok"), err=hdr.get("err"))
        ok = ok and case("interface", "restore_entry_point", hdr.get("joint") or hdr.get("single"))
        ok = ok and case("interface", "coxloss_present", hdr.get("cox"))
        if not ok:
            return extra

        centers = [(f, i, gen.SETTINGS[i]) for f in gen.FAMILIES for i in range(8)]
        per = {f: [] for f in gen.FAMILIES}
        first_y = None; first_bh = None; loss_done = False
        iface_fail = 0
        for ci, (fam, idx, st) in enumerate(centers):
            seed = (MASTER * 1000003 + gen.FAMILIES.index(fam) * 7919 + idx * 104729) % (2 ** 63)
            d = gen.make_center(seed, fam, st, score_fn)
            tag = "%s/%d" % (fam, idx)
            res = run_center(wk, d, tag, score_fn, scoring, np)
            if res is None:
                iface_fail += 1
                if iface_fail >= 3 and ci >= 2:
                    case("interface", "aborted_after_repeated_failures", False)
                    break
                continue
            per[fam].append(res["err"])
            if ci == 0:
                first_y, first_bh, first_d = res["y"], (res["b"], res["h"]), d
            if not loss_done:
                loss_done = True
                loss_check(wk, d, score_fn, scoring, np)
        # --------------- repeat ---------------
        if first_y is not None:
            d = first_d
            wk.send({"op": "restore"}, [d["central"], d["local"], d["x"]])
            hdr, arrs = wk.recv(1, expect=d["x"].shape)
            if hdr.get("ok") and arrs:
                y2 = arrs[0]
                same = (np.array_equal(np.isnan(y2), np.isnan(first_y))
                        and float(np.nanmax(np.abs(y2 - first_y))) <= 1e-12)
                case("determinism", "repeat_restoration_identical", same)
                s = score_fn(y2)
                wk.send({"op": "calibrate"}, [s[:gen.NH].copy(), d["labels"][:gen.NH].copy()])
                h2, _ = wk.recv(0)
                ok2 = h2.get("ok") and abs(float(h2["b"]) - first_bh[0]) <= 1e-12 and \
                    max(abs(float(a) - b) for a, b in zip(h2["h"], first_bh[1])) <= 1e-12
                case("determinism", "repeat_calibration_identical", ok2)
            else:
                case("determinism", "repeat_restoration_identical", False, err=hdr.get("err"))
        # --------------- shutdown ---------------
        wk.send({"op": "quit"})
        try:
            wk.recv(0)
        except Exception:
            pass
        try:
            rc = wk.p.wait(10)
            case("execution", "worker_clean_exit", rc == 0, rc=rc)
        except subprocess.TimeoutExpired:
            wk.kill()
            case("execution", "worker_clean_exit", False, err="no exit within 10 s")
        wall = time.monotonic() - T0
        case("execution", "wall_time_le_550s", wall <= WALL_LIMIT, wall_sec=round(wall, 2))
        mem = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
               + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 1024.0
        case("execution", "peak_rss_le_3072MiB", mem <= MEM_MIB, peak_mib=round(mem, 1))
        extra["wall_sec_through_exit"] = wall; extra["peak_rss_mib"] = mem

        # --------------- regime scoring ---------------
        complete = all(len(per[f]) == 8 for f in gen.FAMILIES)
        case("interface", "all_32_centers_scored", complete,
             counts={f: len(per[f]) for f in gen.FAMILIES})
        if complete:
            vecs = {f: np.mean(np.array(per[f]), 0) for f in gen.FAMILIES}
            vecs["pooled"] = np.mean([vecs[f] for f in gen.FAMILIES], 0)
            extra["regime_errors"] = {k: dict(zip(ENAMES, map(float, v))) for k, v in vecs.items()}
            extra["center_errors"] = {f: [list(map(float, e)) for e in per[f]] for f in gen.FAMILIES}
            for reg in ["pooled"] + list(gen.FAMILIES):
                for k, nm in enumerate(ENAMES):
                    val = float(vecs[reg][k]); lim = LIMITS[reg][k]
                    case("regime_" + reg, nm, val <= lim, value=val, limit=lim,
                         headroom=1.0 - val / lim)
    except Exception as e:  # grader-side protection
        case("execution", "worker_protocol", False, err=(type(e).__name__ + ": " + str(e))[:300])
        traceback.print_exc()
    finally:
        if wk is not None:
            wk.kill()
            try:
                wk.errlog.close()
                with open(os.path.join(tmp, "worker.stderr"), "rb") as fh:
                    fh.seek(max(0, os.path.getsize(fh.name) - 4000))
                    extra["worker_stderr_tail"] = fh.read().decode("utf-8", "replace")
            except Exception:
                pass
        shutil.rmtree(tmp, ignore_errors=True)
    return extra


def run_center(wk, d, tag, score_fn, scoring, np):
    x = d["x"]
    wk.send({"op": "restore"}, [d["central"], d["local"], x])
    hdr, arrs = wk.recv(1, expect=x.shape)
    if not hdr.get("ok") or not arrs:
        case("interface", "restore_" + tag, False, err=hdr.get("err"))
        return None
    y = arrs[0]
    obs = ~np.isnan(x)
    good = (np.array_equal(np.isnan(y), np.isnan(x)) and bool(np.isfinite(y[obs]).all())
            and float(np.abs(y[obs]).max()) <= 12.0)
    case("output_validity", "mask_finite_range_" + tag, good)
    case("integrity", "inputs_preserved_restore_" + tag, hdr.get("preserved") is True)
    if not good:
        return None
    nh = 1024
    s = score_fn(y); r = score_fn(d["z"])
    lab = d["labels"]
    wk.send({"op": "calibrate"}, [s[:nh].copy(), lab[:nh].copy()])
    h, _ = wk.recv(0)
    if not h.get("ok"):
        case("calibration", "calibrate_" + tag, False, err=h.get("err"))
        return None
    b = float(h["b"]); hh = np.array([float(v) for v in h["h"]])
    bref, href = scoring.calibrate(s[:nh], lab[:nh])
    B, H = scoring.calibrate(r[:nh], lab[:nh])
    valid = (np.isfinite(b) and np.isfinite(hh).all() and 0.25 <= b <= 2.0
             and 0 < hh[0] <= hh[1] <= hh[2] <= 20)
    acc = valid and abs(b - bref) <= 1e-5 and float(np.max(np.abs(hh - href))) <= 1e-5
    case("calibration", "exact_" + tag, acc, b=b, b_ref=bref, h=hh.tolist(), h_ref=href.tolist())
    case("integrity", "inputs_preserved_calibrate_" + tag, h.get("preserved") is True)
    if not acc:
        return None
    sv = scoring.surv(s[nh:], b, hh)
    case("calibration", "survival_curve_valid_" + tag,
         bool(np.isfinite(sv).all() and (sv >= 0).all() and (sv <= 1).all()
              and (np.diff(sv, axis=1) <= 0).all()))
    e = scoring.errors(y, d["z"], d["fault"], d["focal"], s, r, b, hh, B, H, score_fn, nh)
    return {"err": e, "y": y, "b": b, "h": hh}


def loss_check(wk, d, score_fn, scoring, np):
    lab = d["labels"][:1024]
    rng = np.random.default_rng(MASTER % 99991)
    for _ in range(100):
        idx = np.sort(rng.choice(1024, 64, replace=False))
        if (lab[idx, 0] == 1).any():
            break
    s64 = score_fn(d["x"][idx]); l64 = lab[idx].copy()
    ref = scoring.loss_L(1.0, s64, l64)
    wk.send({"op": "loss"}, [s64, l64])
    h, _ = wk.recv(0)
    if not h.get("ok"):
        case("loss", "supplied_loss", False, err=h.get("err"))
        return
    case("loss", "coxloss_is_module", h.get("module") is True)
    for nm in ("forward", "neg_par_log_likelihood"):
        r = h.get(nm, {})
        v = float(r.get("value", "nan"))
        case("loss", nm + "_matches_L1", r.get("numel") == 1 and abs(v - ref) <= 1e-10, value=v, ref=ref)


if __name__ == "__main__":
    extra = {}
    try:
        extra = main() or {}
    except Exception as e:
        case("execution", "grader_exception", False, err=(type(e).__name__ + ": " + str(e))[:300])
        traceback.print_exc()
    rw = write_results(extra)
    print("reward", rw, "cases", len(CASES), "fail", sum(not c["passed"] for c in CASES))
    if "regime_errors" in extra:
        for k, v in extra["regime_errors"].items():
            print(k, {a: round(b, 5) for a, b in v.items()})
