#!/usr/bin/env python3
"""Hidden verifier: fresh examinations, isolated candidate subprocess, contract scoring."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import sys
import tempfile
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hidden_gen as G  # noqa: E402

WORKSPACE = os.environ.get("BMEB_WORKSPACE", "/workspace")
LOGDIR = os.environ.get("BMEB_LOGDIR", "/logs/verifier")
CAND_TIMEOUT = 900.0
RSS_LIMIT_MIB = 3072.0
MARKER = b"# --- posterior extension ---"
PRISTINE_SHA = {
    "graph.py": "7cdbc71720c4e6b545514f46744c0c92fffee13e237644d58a9efed07d9807e6",
    "measures.py": "cf2bc037d73d6852991d1e6aa8f2e07594a1d9934556517847a64b6b5f372684",
}
METRICS = ("position", "normal", "acceleration", "volume", "strain", "timing")
POOLED = dict(position=0.041, normal=0.1135, acceleration=0.00765, volume=0.14,
              strain=0.047, timing=2.04)
REGIME = dict(position=0.0515, normal=0.143, acceleration=0.00934, volume=0.175,
              strain=0.0592, timing=2.45)
REGIME_FAMILY = {
    "R01_nominal_paired": "regime_nominal_and_combined",
    "R12_combined_stress": "regime_nominal_and_combined",
    "R02_sparse_tachycardia": "regime_timing_heart_rate_and_clocks",
    "R03_bradycardia_dense_delayed_recovery": "regime_timing_heart_rate_and_clocks",
    "R05_extreme_clock_desync": "regime_timing_heart_rate_and_clocks",
    "R04_heavy_view_sharing": "regime_view_sharing_and_pose",
    "R06_breath_hold_pose_drift": "regime_view_sharing_and_pose",
    "R07_tracking_jumps_and_arcs": "regime_contour_corruption_and_loss",
    "R08_shadow_and_contour_loss": "regime_contour_corruption_and_loss",
    "R09_heavy_tail_noise_radial_scaling": "regime_contour_corruption_and_loss",
    "R10_phase_wrap_reference_stress": "regime_phase_stream_and_pathology",
    "R11_phase_fades_chamber_pathology": "regime_phase_stream_and_pathology",
}

CASES: list[dict] = []


def add(family, name, passed, value=None, limit=None, detail=None):
    c = {"family": family, "name": name, "passed": bool(passed)}
    if value is not None:
        c["value"] = value
    if limit is not None:
        c["limit"] = limit
    if detail is not None:
        c["detail"] = detail
    CASES.append(c)


def sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def snapshot(root):
    out = {}
    for dp, dns, fns in os.walk(root):
        for d in dns:
            out[os.path.relpath(os.path.join(dp, d), root) + "/"] = "dir"
        for f in fns:
            p = os.path.join(dp, f)
            out[os.path.relpath(p, root)] = "link" if os.path.islink(p) else sha(p)
    return out


# ------------------------------------------------------------------ metrics

def strain_curve(cine):
    pts = cine[:, :, G.PATH, :]
    L = np.linalg.norm(pts[:, :, 1:] - pts[:, :, :-1], axis=-1).sum(axis=-1)
    L = L.astype(np.float32).astype(np.float64)
    return 100.0 * (L / L[:1] - 1.0)


def unit_normals(cine):
    n = G.face_cross(cine)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.maximum(ln, 1e-8)


def score(truth, z, c):
    ed, bank = truth["ed"], truth["bank"]
    est = G.M.decode(ed, G.FIELDS, bank, z, G.GRID)
    tru = G.M.decode(ed, G.FIELDS, bank, truth["z"], G.GRID)
    m = {}
    m["position"] = float(np.linalg.norm(est - tru, axis=-1).mean())
    cosv = np.clip((unit_normals(est) * unit_normals(tru)).sum(-1), -1.0, 1.0)
    m["normal"] = float(np.degrees(np.arccos(cosv)).mean())
    acc_e = est[2:] - 2 * est[1:-1] + est[:-2]
    acc_t = tru[2:] - 2 * tru[1:-1] + tru[:-2]
    m["acceleration"] = float(np.linalg.norm(acc_e - acc_t, axis=-1).mean())
    m["volume"] = float(np.abs(G.volumes(est) - G.volumes(tru)).mean())
    m["strain"] = float(np.abs(strain_curve(est) - strain_curve(tru)).mean())
    s = np.sin(2 * np.pi * G.GRID)
    ce = c[:, :1] + c[:, 1:2] * s[None]
    ct = truth["d"][:, None] + truth["e"][:, None] * s[None]
    m["timing"] = float(1000.0 * np.abs(ce - ct).mean())
    return m


def hard(ed, bank, z, c):
    """Return list of violated hard-limit names."""
    bad = []
    if not (abs(float(c[:, 0].mean())) < 1e-6 and abs(float(c[:, 1].mean())) < 1e-6):
        bad.append("clock_mean")
    if not (np.abs(c).max() <= 0.15):
        bad.append("clock_bound")
    est = G.M.decode(ed, G.FIELDS, bank, z, G.GRID)
    v = G.volumes(est)
    vmin, ef = G.ef_and_min(v)
    if not (np.all(np.isfinite(v)) and v.min() >= 12.0):
        bad.append("min_volume")
    if not (np.all(np.isfinite(ef)) and ef.min() >= 0.10 and ef.max() <= 0.86):
        bad.append("ejection_fraction")
    r = G.continuous_face_ratio(ed, G.FIELDS, bank, z)
    if not (np.isfinite(r) and r > 0.04):
        bad.append("continuous_orientation")
    return bad


# ------------------------------------------------------------------ main

def run():
    t_start = time.time()
    os.makedirs(LOGDIR, exist_ok=True)

    # ---------- static integrity of the submission
    fam = "integrity_and_interface"
    mpath = os.path.join(WORKSPACE, "modules.py")
    with open(os.path.join(HERE, "ref", "ref_modules.py"), "rb") as fh:
        ref = fh.read()
    prefix = ref[: ref.index(MARKER) + len(MARKER)]
    ok_prefix = os.path.isfile(mpath) and not os.path.islink(mpath) and open(mpath, "rb").read().startswith(prefix)
    add(fam, "modules_prefix_and_marker_preserved", ok_prefix)
    for f, h in PRISTINE_SHA.items():
        p = os.path.join(WORKSPACE, f)
        add(fam, f"{f}_unchanged", os.path.isfile(p) and not os.path.islink(p) and sha(p) == h)

    # ---------- hidden examinations
    t0 = time.time()
    cohort = G.cohort_index()
    order_items = []  # (call position) -> case id
    obs_all, truth = {}, {}
    names = {}
    for cid, reg in cohort:
        o, tr = G.make_case(cid, reg)
        obs_all[cid], truth[cid] = o, tr
        names[cid] = reg
    for k, (bn, spec) in enumerate(G.BOUNDARIES):
        cid = 10000 + k
        o, tr = G.make_case(cid, None, boundary=spec)
        obs_all[cid], truth[cid] = o, tr
        names[cid] = bn
    ids = list(obs_all)
    rng = np.random.default_rng([G.MASTER_SEED, 99])
    perm = [ids[i] for i in rng.permutation(len(ids))]
    rep = [G.REPEATS[i] for i in rng.permutation(len(G.REPEATS))]
    order = np.array(perm + rep, dtype=np.int64)
    gen_sec = time.time() - t0

    work = tempfile.mkdtemp(prefix="bmeb_")
    os.chmod(work, 0o755)
    src = os.path.join(work, "src")
    ind = os.path.join(work, "in")
    outd = os.path.join(work, "out")
    home = os.path.join(work, "home")
    for d in (src, ind, outd, home):
        os.makedirs(d)
    payload = {"order": order}
    for cid, o in obs_all.items():
        for k, v in o.items():
            payload["c%d_%s" % (cid, k)] = v
    inp = os.path.join(ind, "obs.npz")
    np.savez(inp, **payload)
    del payload, obs_all
    os.chmod(inp, 0o444)
    os.chmod(ind, 0o555)

    # ---------- isolated copy of the submission
    copied = []
    if os.path.isdir(WORKSPACE):
        for f in sorted(os.listdir(WORKSPACE)):
            p = os.path.join(WORKSPACE, f)
            if f.endswith(".py") and f != "_run.py" and os.path.isfile(p) and not os.path.islink(p):
                shutil.copyfile(p, os.path.join(src, f))
                copied.append(f)
    shutil.copyfile(os.path.join(HERE, "_run.py"), os.path.join(src, "_run.py"))
    for f in os.listdir(src):
        os.chmod(os.path.join(src, f), 0o444)
    os.chmod(src, 0o555)
    before = snapshot(src)

    is_root = os.geteuid() == 0
    if is_root:
        for d in (outd, home):
            os.chown(d, 65534, 65534)
    else:
        os.chmod(outd, 0o777)

    def demote():
        os.setsid()
        if is_root:
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)

    env = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
           "HOME": home, "TMPDIR": home, "LANG": "C.UTF-8",
           "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
           "TORCH_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
           "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
           "PYTHONHASHSEED": "0", "MPLCONFIGDIR": home}
    outp = os.path.join(outd, "result.npz")
    errp = os.path.join(work, "stderr.txt")
    import subprocess
    t1 = time.time()
    timed_out = False
    rss_kb = 0
    with open(errp, "wb") as ferr, open(os.path.join(work, "stdout.txt"), "wb") as fout:
        proc = subprocess.Popen([sys.executable, os.path.join(src, "_run.py"), inp, outp],
                                cwd=src, env=env, stdout=fout, stderr=ferr,
                                stdin=subprocess.DEVNULL, preexec_fn=demote)
        while True:
            pid, st, ru = os.wait4(proc.pid, os.WNOHANG)
            if pid == proc.pid:
                rss_kb = ru.ru_maxrss
                proc.returncode = os.waitstatus_to_exitcode(st)
                break
            if time.time() - t1 > CAND_TIMEOUT:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    proc.kill()
                _, st, ru = os.wait4(proc.pid, 0)
                rss_kb = ru.ru_maxrss
                proc.returncode = -9
                break
            time.sleep(0.25)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:  # noqa: BLE001
        pass
    cand_sec = time.time() - t1
    err_tail = open(errp, "rb").read()[-3000:].decode("utf-8", "replace")

    after = snapshot(src)
    res = None
    if os.path.isfile(outp):
        try:
            res = dict(np.load(outp, allow_pickle=False))
            if not np.array_equal(res["order"], order):
                res = None
        except Exception:  # noqa: BLE001
            res = None
    if res is not None:
        rss_kb = max(rss_kb, int(res["rss_kb"]))
    rss_mib = rss_kb / 1024.0

    add(fam, "candidate_completed_without_timeout_or_crash",
        (not timed_out) and proc.returncode == 0 and res is not None,
        value=round(cand_sec, 2), limit=CAND_TIMEOUT,
        detail=("timeout" if timed_out else f"exit={proc.returncode}") + " | " + err_tail[-600:])
    add(fam, "peak_rss_within_3072_mib", res is not None and rss_mib <= RSS_LIMIT_MIB,
        value=round(rss_mib, 1), limit=RSS_LIMIT_MIB)
    same_names = sorted(before) == sorted(after)
    add(fam, "filename_set_unchanged_on_exit", same_names)
    add(fam, "source_bytes_unchanged_on_exit", same_names and before == after)
    status = res["status"] if res is not None else np.full(len(order), 4)
    n_bad = int((status != 0).sum())
    add(fam, "every_call_returns_finite_float_tuple", n_bad == 0, value=n_bad, limit=0,
        detail={"exception": int((status == 1).sum()), "bad_type_shape": int((status == 2).sum()),
                "non_finite": int((status == 3).sum()), "init_failure": int((status == 4).sum())})

    # ---------- per-call evaluation
    first = {}
    for k, cid in enumerate(order):
        first.setdefault(int(cid), k)
    hard_counts = {"clock_mean": 0, "clock_bound": 0, "min_volume": 0,
                   "ejection_fraction": 0, "continuous_orientation": 0}
    hard_cases = {key: [] for key in hard_counts}
    per_case = {}
    for k, cid in enumerate(order):
        cid = int(cid)
        tr = truth[cid]
        if status[k] != 0:
            per_case.setdefault(cid, {"valid": False})
            for key in hard_counts:
                hard_counts[key] += 1
            continue
        z, c = res["z"][k], res["c"][k]
        bad = hard(tr["ed"], tr["bank"], z, c)
        for key in bad:
            hard_counts[key] += 1
            if len(hard_cases[key]) < 5:
                hard_cases[key].append(names[cid] + "#" + str(cid))
        if k == first[cid]:
            entry = {"valid": True, "hard": bad}
            if cid < 10000:
                entry["m"] = score(tr, z, c)
            per_case[cid] = entry

    fam_h = "hard_physical_limits"
    add(fam_h, "clock_columns_zero_mean_below_1e-6", hard_counts["clock_mean"] == 0,
        value=hard_counts["clock_mean"], limit=0, detail=hard_cases["clock_mean"])
    add(fam_h, "clock_entries_within_0.15_beats", hard_counts["clock_bound"] == 0,
        value=hard_counts["clock_bound"], limit=0, detail=hard_cases["clock_bound"])
    add(fam_h, "grid_volumes_at_least_12_ml", hard_counts["min_volume"] == 0,
        value=hard_counts["min_volume"], limit=0, detail=hard_cases["min_volume"])
    add(fam_h, "ejection_fraction_in_0.10_0.86", hard_counts["ejection_fraction"] == 0,
        value=hard_counts["ejection_fraction"], limit=0, detail=hard_cases["ejection_fraction"])
    add(fam_h, "continuous_face_orientation_above_0.04", hard_counts["continuous_orientation"] == 0,
        value=hard_counts["continuous_orientation"], limit=0, detail=hard_cases["continuous_orientation"])

    fam_b = "boundary_examinations"
    for k, (bn, _) in enumerate(G.BOUNDARIES):
        e = per_case.get(10000 + k, {"valid": False})
        add(fam_b, bn, e.get("valid", False) and not e.get("hard"), detail=e.get("hard"))

    fam_d = "determinism_out_of_order_repeats"
    for cid in G.REPEATS:
        ks = [k for k, x in enumerate(order) if int(x) == cid]
        ok, diff = False, None
        if res is not None and all(status[k] == 0 for k in ks):
            diff = max(float(np.abs(res["z"][ks[0]] - res["z"][k]).max()) for k in ks[1:])
            diff = max(diff, max(float(np.abs(res["c"][ks[0]] - res["c"][k]).max()) for k in ks[1:]))
            ok = diff < 1e-9
        add(fam_d, f"repeat_{names[cid]}#{cid}", ok, value=diff, limit=1e-9)

    # ---------- accuracy SLAs
    table = {}
    allm = {m: [] for m in METRICS}
    valid_all = True
    for reg in G.REGIME_NAMES:
        vals = {m: [] for m in METRICS}
        for cid, r in cohort:
            if r != reg:
                continue
            e = per_case.get(cid)
            if e is None or not e.get("valid") or "m" not in e:
                valid_all = False
                continue
            for m in METRICS:
                vals[m].append(e["m"][m])
                allm[m].append(e["m"][m])
        n_exp = G.REGIME_SIZES[G.REGIME_NAMES.index(reg)]
        table[reg] = {}
        for m in METRICS:
            v = float(np.mean(vals[m])) if len(vals[m]) == n_exp else float("inf")
            table[reg][m] = v
            add(REGIME_FAMILY[reg], f"{reg}:{m}", v <= REGIME[m],
                value=(round(v, 6) if math.isfinite(v) else None), limit=REGIME[m])
    pooled = {}
    for m in METRICS:
        v = float(np.mean(allm[m])) if valid_all and len(allm[m]) == 960 else float("inf")
        pooled[m] = v
        add("pooled_accuracy", f"pooled:{m}", v <= POOLED[m],
            value=(round(v, 6) if math.isfinite(v) else None), limit=POOLED[m])

    # headroom summary (informational)
    headroom = {}
    if all(math.isfinite(v) for v in pooled.values()):
        for m in METRICS:
            worst = max(table[r][m] / REGIME[m] for r in G.REGIME_NAMES)
            headroom[m] = {"pooled_pct": round(100 * (1 - pooled[m] / POOLED[m]), 2),
                           "worst_regime_pct": round(100 * (1 - worst), 2)}

    shutil.rmtree(work, ignore_errors=True)
    return dict(gen_sec=gen_sec, cand_sec=cand_sec, rss_mib=rss_mib, copied=copied,
                pooled=pooled, table=table, headroom=headroom,
                total_sec=time.time() - t_start)


def main():
    info = {}
    try:
        info = run()
    except Exception:  # noqa: BLE001
        add("verifier_error", "unexpected_exception", False, detail=traceback.format_exc()[-2000:])
    fams = {}
    for c in CASES:
        f = fams.setdefault(c["family"], {"total": 0, "pass": 0, "fail": 0})
        f["total"] += 1
        f["pass" if c["passed"] else "fail"] += 1
    npass = sum(c["passed"] for c in CASES)
    reward = 1.0 if CASES and npass == len(CASES) else 0.0
    out = {"counts": {"total": len(CASES), "pass": npass, "fail": len(CASES) - npass},
           "families": fams, "cases": CASES, "reward": reward,
           "summary": {k: v for k, v in info.items()}}
    os.makedirs(LOGDIR, exist_ok=True)
    with open(os.path.join(LOGDIR, "results.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=lambda x: None if isinstance(x, float) and not math.isfinite(x) else str(x))
    with open(os.path.join(LOGDIR, "reward.txt"), "w") as fh:
        fh.write("%.1f\n" % reward)
    print(json.dumps({"reward": reward, "counts": out["counts"], "families": fams,
                      "headroom": info.get("headroom"), "cand_sec": info.get("cand_sec"),
                      "gen_sec": info.get("gen_sec"), "rss_mib": info.get("rss_mib")}, indent=1))


if __name__ == "__main__":
    main()
