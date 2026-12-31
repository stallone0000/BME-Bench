"""Hidden verifier for the registered slice forecast task (independent Role B grader).

Runs every candidate job in a fresh, unprivileged process, then replays both mechanical
branches at the candidate scores with the reference engine and scores the withheld scan.
"""
import os
import sys
import json
import time
import shutil
import resource
import tempfile
import subprocess
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import cohort as C  # noqa: E402
from ref_mech import physics, X, Y, E, N  # noqa: E402
from ref_td import TimeDependentPDEVariationalProblem  # noqa: E402

WS = os.environ.get("BME_WORKSPACE", "/workspace")
LOGDIR = os.environ.get("BME_LOGDIR", "/logs/verifier")
T_START = time.time()
DEADLINE = float(os.environ.get("BME_DEADLINE", "545"))
MEM_LIMIT_KB = 3 * 1024 * 1024
ZMAX = 2.35
TRAJ_TOL = 1e-7
POOLED = dict(frac=0.01325, disp=0.00214, stress=0.00260, logE=0.0144, logDG=0.181)
REGMAX = dict(frac=0.0171, disp=0.00300, stress=0.00319, logE=0.0193, logDG=0.228)
DICE_MIN = 0.70
DET_RANGE = (0.60, 1.45)

cases = []


def case(family, name, ok, **info):
    ok = bool(ok)
    cases.append(dict(family=family, name=name, passed=ok, **info))
    return ok


# ---------------------------------------------------------------------------
# candidate execution
# ---------------------------------------------------------------------------
UNPRIV = os.geteuid() == 0


def run_job(tag, payload, timeout):
    jd = tempfile.mkdtemp(prefix="bmejob_")
    try:
        shutil.copy(os.path.join(HERE, "worker.py"), os.path.join(jd, "worker.py"))
        np.savez(os.path.join(jd, "in.npz"), **payload)
        env = {k: v for k, v in os.environ.items() if not k.startswith("BME_")}
        env.update(HOME=jd, TMPDIR=jd, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TORCH_NUM_THREADS="1")
        kw = {}
        if UNPRIV:
            os.chown(jd, 65534, 65534)
            for f in os.listdir(jd):
                os.chown(os.path.join(jd, f), 65534, 65534)
            kw = dict(user=65534, group=65534, extra_groups=[])
        os.chmod(jd, 0o700)
        remaining = DEADLINE - (time.time() - T_START)
        tmo = max(1.0, min(timeout, remaining))
        t0 = time.time()
        before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        try:
            p = subprocess.Popen([sys.executable, os.path.join(jd, "worker.py"), jd, WS], cwd=WS,
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 start_new_session=True, **kw)
            try:
                log, _ = p.communicate(timeout=tmo)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 9)
                p.communicate()
                return dict(status="timeout", sec=time.time() - t0)
        except Exception as e:  # noqa: BLE001
            return dict(status="spawn_error", error=repr(e))
        sec = time.time() - t0
        maxrss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        res = dict(status="crash", sec=sec, rc=p.returncode, maxrss_kb=max(maxrss, before),
                   log=log.decode("utf8", "replace")[-1500:])
        op = os.path.join(jd, "out.npz")
        if os.path.exists(op):
            try:
                with np.load(op, allow_pickle=False) as f:
                    out = {k: np.array(f[k]) for k in f.files}
                res.update(out=out, status=str(out.get("status", "crash")))
            except Exception as e:  # noqa: BLE001
                res.update(status="bad_output", error=repr(e))
        return res
    finally:
        shutil.rmtree(jd, ignore_errors=True)


# ---------------------------------------------------------------------------
# reference replay helpers
# ---------------------------------------------------------------------------
def replay(scans, Zb, finite):
    fields = scans["mean"] + np.einsum("bcek,bk->bce", scans["modes"], Zb)
    path = TimeDependentPDEVariationalProblem(scans["times"]).solveFwd(scans["initial"], fields, finite)
    T = len(scans["times"])
    B = Zb.shape[0]
    fr = np.stack([path.data[i][0] for i in range(T)], 1)
    disp = np.stack([path.data[i][1][0] for i in range(T)], 1)
    P5 = np.stack([np.broadcast_to(c, (B, E)) for c in path.data[-1][1][1]], -1)
    t5 = scans["times"][-1]
    return dict(fields=fields, frac=fr, disp=disp, P=P5, logE=fields[:, 0],
                logD=fields[:, 1] + t5 * fields[:, 3], logG=fields[:, 2] + t5 * fields[:, 4])


def validate_Z(out, B):
    if out is None or "Z" not in out:
        return False, "no scores"
    if str(out.get("Z_dtype")) != "float64":
        return False, "dtype %s" % out.get("Z_dtype")
    Z = out["Z"]
    if Z.shape != (B, 33):
        return False, "shape %s" % (Z.shape,)
    if not np.isfinite(Z).all():
        return False, "nonfinite"
    if np.abs(Z[:, :32]).max() > ZMAX:
        return False, "score out of range %.6g" % np.abs(Z[:, :32]).max()
    if Z[:, 32].min() < 0 or Z[:, 32].max() > 1:
        return False, "weight out of range"
    return True, ""


def physics_ok(rep):
    fr = rep["frac"]
    okf = np.isfinite(fr).all((1, 2)) & (fr >= 0).all((1, 2)) & (fr <= 1).all((1, 2))
    J = C.nodal_detJ(rep["disp"])
    okj = np.isfinite(J).all((1, 2)) & (J >= DET_RANGE[0]).all((1, 2)) & (J <= DET_RANGE[1]).all((1, 2))
    return okf & okj, float(np.nanmin(J)), float(np.nanmax(J))


def trajectory_ok(out, key, rep, B):
    if key not in out or str(out.get(key + "_dtype")) != "float64":
        return False, "missing or non-float64 prediction"
    P = out[key]
    if P.shape != (B, 5, N, 3):
        return False, "shape %s" % (P.shape,)
    ref = np.concatenate([rep["frac"][:, 1:, :, None], rep["disp"][:, 1:]], -1)
    if not np.isfinite(P).all():
        return False, "nonfinite"
    err = float(np.abs(P - ref).max())
    return err <= TRAJ_TOL, "max abs err %.3e" % err


def dice(a, b):
    ma, mb = a > 0.25, b > 0.25
    s = ma.sum(1) + mb.sum(1)
    inter = (ma & mb).sum(1)
    return np.where(s == 0, 1.0, 2.0 * inter / np.maximum(s, 1))


def metrics(rs, rf, w, truth):
    wm = w[:, None]
    mix = lambda a, b: (1 - w.reshape((-1,) + (1,) * (a.ndim - 1))) * a + \
        w.reshape((-1,) + (1,) * (a.ndim - 1)) * b
    fr = mix(rs["frac"][:, 5], rf["frac"][:, 5])
    du = mix(rs["disp"][:, 5], rf["disp"][:, 5])
    P = mix(rs["P"], rf["P"])
    lE = mix(rs["logE"], rf["logE"])
    lDG = np.concatenate([mix(rs["logD"], rf["logD"]), mix(rs["logG"], rf["logG"])], 1)
    tDG = np.concatenate([truth["logD"], truth["logG"]], 1)
    del wm
    rm = lambda a, b: np.sqrt(((a - b) ** 2).reshape(len(a), -1).mean(1))
    return dict(frac=rm(fr, truth["frac"]), disp=rm(du, truth["disp"]), stress=rm(P, truth["P"]),
                logE=rm(lE, truth["logE"]), logDG=rm(lDG, tDG)), dice(fr, truth["frac"])


def payload_from(scans, predict=True):
    p = dict(scans)
    p["__mode__"] = np.array("calibrate")
    p["__predict__"] = np.array("1" if predict else "0")
    return p


# ---------------------------------------------------------------------------
# job families
# ---------------------------------------------------------------------------
def transport_job():
    rng = np.random.default_rng([C.SEED0, 777])
    payload = {"__mode__": np.array("transport")}
    refs = []
    k = 0
    for fin in (False, True, True, False, True):
        B = int(rng.integers(3, 9))
        u = np.clip(rng.uniform(-0.2, 1.2, (B, N)), 0, 1)  # includes exact 0 and 1 entries
        logE = rng.normal(rng.uniform(-1.4, 0.4), 0.35, (B, E))
        phi = np.clip(C.make_initial(rng, dict(C.BASE, edge=bool(k % 2)), B) + 0.1 * rng.random((B, N)), 0, 1)
        st = physics.solve_mechanics(phi, physics.material(logE), fin)
        logD = rng.normal(rng.uniform(-1.5, 0.5), 0.6, (B, E))
        logG = rng.normal(rng.uniform(-2.5, -0.5), 0.5, (B, E))
        dt = float([0.5, 1.0, 1.75, 2.5, 3.0][k])
        q = physics(u.copy(), st, logD, logG, dt)
        refs.append(q)
        disp, Pt, J, p, F = st
        payload.update({"u_old_%d" % k: u, "disp_%d" % k: disp,
                        "P_%d" % k: np.stack([np.broadcast_to(c, (B, E)) for c in Pt]),
                        "J_%d" % k: np.asarray(J, float), "p_%d" % k: np.asarray(p, float),
                        "F_%d" % k: np.stack([np.broadcast_to(np.asarray(c, float), (B, E)) for c in F]),
                        "finite_%d" % k: np.array(int(fin)), "logD_%d" % k: logD,
                        "logG_%d" % k: logG, "dt_%d" % k: np.array(dt)})
        k += 1
    res = run_job("transport", payload, 90)
    out = res.get("out", {})
    for k, q in enumerate(refs):
        got = out.get("q_%d" % k)
        ok = res["status"] == "ok" and got is not None and str(out.get("q_dtype_%d" % k)) == "float64" \
            and got.shape == q.shape and np.isfinite(got).all() and float(np.abs(got - q).max()) <= TRAJ_TOL
        err = float(np.abs(got - q).max()) if (got is not None and got.shape == q.shape) else None
        case("transport_operator", "transport_step_%d" % k, ok, max_abs_err=err, status=res["status"],
             trace=str(out.get("trace", ""))[-600:] if not ok else "")


def regime_job(r, scans, truth, name, accuracy=True, timeout=200):
    B = scans["initial"].shape[0]
    res = run_job(name, payload_from(scans), timeout)
    out = res.get("out", {})
    info = dict(status=res["status"], sec=round(res.get("sec", -1), 2),
                maxrss_mb=round(res.get("maxrss_kb", 0) / 1024, 1))
    ok_run = case("interface", name + ":run", res["status"] == "ok", **info,
                  trace=str(out.get("trace", res.get("log", "")))[-800:] if res["status"] != "ok" else "")
    case("resources", name + ":memory", res.get("maxrss_kb", 0) <= MEM_LIMIT_KB, **info)
    case("isolation", name + ":no_input_mutation", ok_run and int(out.get("mutated", 1)) == 0)
    okz, why = validate_Z(out, B) if ok_run else (False, "run failed")
    case("interface", name + ":scores", okz, why=why)
    if not okz:
        return None
    Z = out["Z"]
    rs = replay(scans, Z[:, :16], False)
    rf = replay(scans, Z[:, 16:32], True)
    for key, rep in (("pred_small", rs), ("pred_finite", rf)):
        ok, why = trajectory_ok(out, key, rep, B)
        case("trajectory_replay", "%s:%s" % (name, key), ok, why=why)
    ps, jmin_s, jmax_s = physics_ok(rs)
    pf, jmin_f, jmax_f = physics_ok(rf)
    case("physical_admissibility", name + ":small_strain_branch", ps.all(), n_bad=int((~ps).sum()),
         detJ=[round(jmin_s, 4), round(jmax_s, 4)])
    case("physical_admissibility", name + ":finite_strain_branch", pf.all(), n_bad=int((~pf).sum()),
         detJ=[round(jmin_f, 4), round(jmax_f, 4)])
    if not accuracy:
        return dict(Z=Z)
    m, d = metrics(rs, rf, Z[:, 32], truth)
    sel = truth["branch"]
    w = Z[:, 32]
    return dict(Z=Z, means={k: float(v.mean()) for k, v in m.items()}, dice=d, sec=res.get("sec"),
                branch_acc=float(((w > 0.5) == sel).mean()), wbar=float(np.abs(w - sel).mean()))


def main():
    os.makedirs(LOGDIR, exist_ok=True)
    summary = dict(regimes={})
    try:
        transport_job()
        regime_means = []
        for r in range(len(C.REGIMES)):
            name = C.REGIMES[r]["name"]
            scans, truth = C.make_regime(r)
            res = regime_job(r, scans, truth, name)
            if res is None:
                for k in POOLED:
                    case("accuracy_regime", "%s:%s" % (name, k), False, why="no valid output")
                case("dice", name + ":dice", False, why="no valid output")
                regime_means.append(None)
                continue
            for k, lim in REGMAX.items():
                v = res["means"][k]
                case("accuracy_regime", "%s:%s" % (name, k), v <= lim, value=v, limit=lim,
                     headroom=round(1 - v / lim, 4))
            dmin = float(res["dice"].min())
            case("dice", name + ":dice", dmin >= DICE_MIN, min_dice=dmin,
                 n_below=int((res["dice"] < DICE_MIN).sum()))
            regime_means.append(res["means"])
            summary["regimes"][name] = dict(means=res["means"], min_dice=dmin, sec=res["sec"],
                                            branch_acc=res["branch_acc"], mean_abs_w_err=res["wbar"])
        for k, lim in POOLED.items():
            if any(m is None for m in regime_means):
                case("accuracy_pooled", "pooled:" + k, False, why="missing regime")
                continue
            v = float(np.mean([m[k] for m in regime_means]))
            case("accuracy_pooled", "pooled:" + k, v <= lim, value=v, limit=lim, headroom=round(1 - v / lim, 4))
        # boundary batches: single subject and whole-channel blackouts (validity + physics)
        s1, t1 = C.make_regime(11, B_override=1)
        regime_job(11, s1, t1, "B1_single_subject", accuracy=False, timeout=60)
        s8, t8 = C.make_regime(0, B_override=8)
        d = s8["data"]
        d[0, :, :, 1:] = np.nan          # no displacement at all
        d[1, :, :, 0] = np.nan           # no fraction at all
        d[2, 0:3] = np.nan               # only one observed scan
        d[3, 1, :, 1] = np.nan           # one component missing at one scan
        d[4, :, ::2, :] = np.nan         # half the nodes missing everywhere
        s8["data"] = d
        regime_job(0, s8, t8, "B8_channel_blackout", accuracy=False, timeout=60)
        # determinism: an identical batch in two fresh processes
        sd, td = C.make_regime(9, B_override=12)
        za = regime_job(9, sd, td, "DET_run_a", accuracy=False, timeout=60)
        zb = regime_job(9, sd, td, "DET_run_b", accuracy=False, timeout=60)
        if za is not None and zb is not None:
            dz = float(np.abs(za["Z"] - zb["Z"]).max())
            case("determinism", "identical_batch_repeat", dz <= 1e-6, max_abs_diff=dz)
        else:
            case("determinism", "identical_batch_repeat", False, why="run failed")
    except Exception:  # grader-side failure is never a pass
        case("grader", "internal_error", False, trace=traceback.format_exc()[-2000:])
    fam = {}
    for c in cases:
        f = fam.setdefault(c["family"], dict(total=0, pass_=0, fail=0))
        f["total"] += 1
        f["pass_" if c["passed"] else "fail"] += 1
    fam = {k: dict(total=v["total"], pass_count=v["pass_"], fail=v["fail"]) for k, v in fam.items()}
    P = sum(c["passed"] for c in cases)
    allok = len(cases) > 0 and P == len(cases)
    res = dict(counts=dict(total=len(cases), **{"pass": P}, fail=len(cases) - P), families=fam,
               cases=cases, summary=summary, elapsed_sec=round(time.time() - T_START, 1),
               reward=1.0 if allok else 0.0)
    with open(os.path.join(LOGDIR, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    with open(os.path.join(LOGDIR, "reward.txt"), "w") as f:
        f.write("1.0\n" if allok else "0.0\n")
    print(json.dumps(dict(counts=res["counts"], families=fam, elapsed=res["elapsed_sec"]), indent=1))
    for c in cases:
        if not c["passed"]:
            print("FAIL", c["family"], c["name"], {k: v for k, v in c.items() if k not in ("family", "name", "passed")})


if __name__ == "__main__":
    main()
