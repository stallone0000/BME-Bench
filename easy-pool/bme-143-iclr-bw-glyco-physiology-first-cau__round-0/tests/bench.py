import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
from numba import njit

ROOT = Path("/workspace")
RESULTS_PATH = Path("/logs/verifier/results.json")
MARK = b"    # BEGIN implementation\n"
HASH = {
    "observer.py": "86ac810d1bbdd24ae3305606a4d6f2f842fee579210ffa1b8f0a600eaf953deb",
    "physiology.py": "eef1c41ec2305e9f19afd7d2a8a945c2fc9c116aa99332f669ffc472e16c7be9",
    "controller.py": "ba712a8d017dd1eaa9ab23c444ba8c824dec5d12fadce422e2598d4aad7eda16",
}
N = 288
REPS = 20
KEY = 847291
MEM_LIMIT_KIB = 3 * 1024 * 1024  # 3 GiB

REGIME_NAMES = [
    "R00_fast_unannounced_snacks",
    "R01_slow_unannounced_dropouts",
    "R02_high_noise_ar_dropouts",
    "R03_neg_sensor_offset",
    "R04_pos_offset_unannounced_dropouts",
    "R05_large_slow_meals_si_shift_long_gap",
    "R06_neg_offset_high_report_dropouts",
    "R07_fast_lagged_triple_snacks",
    "R08_slow_large_pos_offset_unannounced",
    "R09_extreme_si_shift_triple_snacks_gap",
    "R10_severe_neg_offset_high_noise_gap",
    "R11_severe_pos_offset_slow_gut_gap",
]

# insulin, interstitial, gut, noise, AR, reporting, meal scale, SI amplitude,
# sustained offset, missing length, snack count
STRESS = [
    (43,  8, 24, 2.2, 0.35, 0.00, 1.00, 0.10,   0, 0, 2),
    (57, 16, 38, 2.4, 0.50, 0.00, 1.03, 0.14,   0, 4, 1),
    (49, 13, 34, 4.7, 0.55, 0.40, 0.95, 0.16,   0, 3, 2),
    (47, 11, 29, 2.8, 0.38, 0.30, 1.00, 0.14, -35, 0, 1),
    (46, 14, 32, 2.5, 0.55, 0.00, 0.91, 0.13,  32, 4, 2),
    (52,  9, 43, 2.4, 0.38, 0.20, 1.10, 0.19,   0, 6, 2),
    (54, 12, 27, 3.0, 0.48, 0.75, 1.06, 0.17, -29, 4, 1),
    (42, 15, 26, 2.5, 0.32, 0.10, 0.96, 0.16,   0, 2, 3),
    (56, 10, 44, 3.0, 0.60, 0.00, 1.10, 0.12,  27, 0, 2),
    (44,  9, 36, 2.0, 0.30, 0.60, 1.07, 0.20,   0, 5, 3),
    (50, 14, 31, 3.7, 0.50, 0.20, 1.05, 0.17, -38, 4, 2),
    (52, 12, 39, 3.1, 0.42, 0.45, 1.00, 0.18,  36, 5, 2),
]

METRIC_NAMES = [
    "plasma_rmse",
    "basal60_rmse",
    "suspend120_pinball",
    "magni_risk",
    "dose_slew",
]
POOL = [4.62, 22.8, 2.14, 2.40, 1.90]
LOCAL = [6.90, 27.5, 2.81, 2.99, 2.25]


def scenario(group, rep):
    ti, tg, tm, sd, rho, notify, scale, amp, bias, gap, snacks = STRESS[group]
    rng = np.random.default_rng([KEY, group, rep])
    u = rng.uniform
    bw = u(34, 96)
    tdi = bw * u(0.48, 0.75)
    cr = 480.0 / tdi * u(0.88, 1.12)
    args = (
        bw,
        tdi,
        cr,
        tdi * u(0.39, 0.52) / 1440.0,
        ti + u(-2, 2),
        tg + u(-1, 1),
        tm + u(-2, 2),
    )
    p = PhysioParams.from_clinical(tdi, cr, 1800.0 / tdi, bw, args[3])
    p.tau_i, p.tau_int, p.tau_m = args[4:]
    meals = np.zeros(N)
    report = np.zeros(N)
    times = [int(u(34, 60)), int(u(116, 136)), int(u(202, 218))]
    for j, k in enumerate(times):
        load = (115.0, 140.0, 155.0)[j] * scale * u(0.82, 1.18)
        meals[k] = load
        if rng.random() < notify:
            report[k] = load * u(0.72, 1.36) / p.k_carb
    for j in rng.permutation(3)[:snacks]:
        meals[times[j] + int(u(12, 36))] = u(38.0, 81.0)
    clock = np.arange(N)
    phase = u(0.0, 2.0 * math.pi)
    trend = np.sin(clock * 2.0 * math.pi / N + phase)
    edge = times[int(rng.integers(3))] + int(rng.integers(5, 19))
    si = 1.0 + amp * (0.60 * trend + 0.55 * ((-1) ** rep) * np.tanh((clock - edge) / 3.0)) + u(-0.04, 0.04)
    noise = rng.normal(size=N)
    for k in range(1, N):
        noise[k] = rho * noise[k - 1] + math.sqrt(1.0 - rho * rho) * noise[k]
    noise *= sd
    for j, k in enumerate(times):
        if bias and (j + rep) % 3:
            start = k + int(rng.integers(-10, 41))
            noise[start : start + int(rng.integers(4, 10))] += bias * u(0.87, 1.12)
        if gap:
            start = k + int(rng.integers(-3, 28))
            noise[start : start + gap] = np.nan
    return args, p, meals, report, si, noise


def magni_risk_array(bg: np.ndarray) -> np.ndarray:
    g = np.maximum(np.asarray(bg, dtype=np.float64), 1.0)
    f = 3.5506 * (np.power(np.log(g), 0.8353) - 3.7932)
    return 10.0 * f * f


@njit
def propagate(x, rate, base, sens, kin, length):
    for _ in range(length):
        x = physio_step_rk2(x, rate, base, 5.0, sens, *kin)
    return x


def exchange(pipe, *values):
    pipe.stdin.write(struct.pack("<%dd" % len(values), *values))
    pipe.stdin.flush()
    data = pipe.stdout.read(32)
    if len(data) != 32:
        raise ValueError("incomplete response from worker")
    return struct.unpack("<4d", data)


def episode(pipe, group, rep, digest):
    args, p, meals, report, si, noise = scenario(group, rep)
    x = np.array([0.0, 0.0, 0.0, 125.0, 125.0, 0.0, 0.0], dtype=np.float64)
    kin = kinetics(p)
    b = prev = p.u_basal
    f = p.isf_0
    u_max = 48.0 / (5.0 * f) + 1e-12
    out = np.empty((N, 6), dtype=np.float64)
    pipe.stdin.write(struct.pack("<7d", *args))
    for k in range(N):
        cgm = x[4] + noise[k]
        if math.isfinite(cgm):
            cgm = min(400.0, max(40.0, cgm))
        g, h, q, u = exchange(pipe, cgm, report[k])
        if not (
            math.isfinite(g)
            and math.isfinite(h)
            and math.isfinite(q)
            and math.isfinite(u)
            and 15.0 <= g <= 600.0
            and 15.0 <= h <= 600.0
            and 15.0 <= q <= 600.0
            and 0.0 <= u <= u_max
        ):
            raise ValueError(
                f"invalid output at regime={group} rep={rep} step={k}: "
                f"g={g}, h={h}, q={q}, u={u}, u_max={u_max}"
            )
        digest.update(struct.pack("<4d", g, h, q, u))
        x[5] += meals[k] / p.tau_m
        s = si[k] * f
        err = propagate(x, b, b, s, kin, 12)[3] - h
        tail = propagate(x, 0.0, b, s, kin, 24)[3] - q
        delta = (u - prev) * 5.0 * f
        prev = u
        now = x[3]
        x = propagate(x, u, b, s, kin, 1)
        out[k] = (now - g, err, max(0.1 * tail, -0.9 * tail), x[3], delta, k)
    return out


def scores(data):
    g, h, q, bg, du, _ = data.reshape(-1, 6).T
    rms = lambda a: float(np.sqrt(np.mean(a * a)))
    return np.array(
        [
            rms(g),
            rms(h),
            float(q.mean()),
            float(magni_risk_array(bg).mean()),
            rms(du),
            float(bg.min()),
            float(bg.max()),
            float(np.mean(bg < 85.0)),
        ],
        dtype=np.float64,
    )


def build_all_case_specs():
    specs = [
        ("submission_files_and_hashes", "integrity_and_interface"),
        ("fixed_methods_and_signatures", "integrity_and_interface"),
        ("output_bounds_and_finiteness", "integrity_and_interface"),
        ("memory_budget_3gib", "integrity_and_interface"),
        ("replay_bit_identical", "safety_and_determinism"),
        ("safety_min_bg_85", "safety_and_determinism"),
        ("safety_max_bg_315", "safety_and_determinism"),
    ]
    for m in METRIC_NAMES:
        specs.append((f"pooled_{m}", "pooled_sla"))
    for idx, rname in enumerate(REGIME_NAMES):
        for m in METRIC_NAMES:
            specs.append((f"R{idx:02d}_{m}", rname))
    return specs


def write_results(cases_map, summary, regime_metrics=None):
    specs = build_all_case_specs()
    cases = []
    families = {}
    for cid, fam in specs:
        entry = cases_map.get(
            cid,
            {
                "id": cid,
                "family": fam,
                "passed": False,
                "value": None,
                "limit": None,
                "detail": "not executed due to earlier failure",
            },
        )
        cases.append(entry)
        frec = families.setdefault(fam, {"pass": 0, "fail": 0, "total": 0})
        frec["total"] += 1
        if entry["passed"]:
            frec["pass"] += 1
        else:
            frec["fail"] += 1
    if regime_metrics:
        for rname, mdict in regime_metrics.items():
            if rname in families:
                families[rname]["metrics"] = mdict
    n_pass = sum(1 for c in cases if c["passed"])
    n_total = len(cases)
    payload = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_total - n_pass},
        "families": families,
        "cases": cases,
        "summary": summary,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = RESULTS_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp_path, RESULTS_PATH)
    return n_pass == n_total


def set_case(cases_map, cid, fam, passed, value=None, limit=None, detail=""):
    cases_map[cid] = {
        "id": cid,
        "family": fam,
        "passed": bool(passed),
        "value": value,
        "limit": limit,
        "detail": detail,
    }


def read_stderr_tail(stderr_path: Path, limit: int = 1200) -> str:
    if not stderr_path.exists():
        return ""
    txt = stderr_path.read_text(errors="replace").strip()
    if len(txt) > limit:
        return txt[-limit:]
    return txt


def run() -> bool:
    start = time.monotonic()
    cases_map = {}
    summary = {
        "seed": KEY,
        "regimes": len(STRESS),
        "reps_per_regime": REPS,
        "steps_per_episode": N,
    }
    regime_metrics = {}
    stderr_tail = ""

    try:
        with tempfile.TemporaryDirectory() as base:
            tmp = Path(base)
            tmp.chmod(0o755)
            # 1. Submission files & fixed-prefix hash verification
            try:
                for name, digest in HASH.items():
                    path = ROOT / name
                    if path.is_symlink() or not path.is_file():
                        raise ValueError(f"invalid submission path: {name}")
                    src = path.read_bytes()
                    if name != "physiology.py" and MARK not in src:
                        raise ValueError(f"missing edit boundary in {name}")
                    fixed = src if name == "physiology.py" else src.partition(MARK)[0]
                    if hashlib.sha256(fixed).hexdigest() != digest:
                        raise ValueError(f"changed fixed code in {name}")
                    (tmp / name).write_bytes(src)
                    (tmp / name).chmod(0o644)
                set_case(
                    cases_map,
                    "submission_files_and_hashes",
                    "integrity_and_interface",
                    True,
                    detail="exact fixed-prefix and physiology.py SHA-256 verified",
                )
            except Exception as exc:
                set_case(
                    cases_map,
                    "submission_files_and_hashes",
                    "integrity_and_interface",
                    False,
                    detail=str(exc),
                )
                summary["error"] = str(exc)
                summary["elapsed_sec"] = round(time.monotonic() - start, 3)
                write_results(cases_map, summary)
                return False

            shutil.copyfile(Path(__file__).with_name("worker.py"), tmp / "worker.py")
            (tmp / "worker.py").chmod(0o644)
            stderr_path = tmp / "worker.stderr"
            stderr_path.touch()
            stderr_path.chmod(0o666)

            sys.path.insert(0, base)
            global PhysioParams, physio_step_rk2, kinetics
            from physiology import PhysioParams, physio_step_rk2, kinetics

            env = dict(
                PATH="/usr/bin:/bin",
                HOME="/tmp",
                OPENBLAS_NUM_THREADS="1",
                NUMBA_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
            )

            with open(stderr_path, "wb") as err_fh:
                with subprocess.Popen(
                    [sys.executable, "-IB", str(tmp / "worker.py"), str(N)],
                    user=65534,
                    group=65534,
                    extra_groups=[],
                    env=env,
                    cwd=base,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=err_fh,
                ) as pipe:
                    try:
                        # 2. Startup integrity & signature handshake
                        ready = pipe.stdout.readline()
                        if ready != b"OK\n":
                            pipe.wait(timeout=10)
                            stderr_tail = read_stderr_tail(stderr_path)
                            msg = f"worker failed startup integrity/import check: {stderr_tail or 'no output'}"
                            set_case(
                                cases_map,
                                "fixed_methods_and_signatures",
                                "integrity_and_interface",
                                False,
                                detail=msg,
                            )
                            summary["error"] = msg
                            summary["elapsed_sec"] = round(time.monotonic() - start, 3)
                            write_results(cases_map, summary)
                            return False
                        set_case(
                            cases_map,
                            "fixed_methods_and_signatures",
                            "integrity_and_interface",
                            True,
                            detail="fixed methods, signatures, and physiology bindings verified",
                        )

                        # 3. Run all 12 hidden regimes x 20 episodes
                        suite = []
                        digest = hashlib.sha256()
                        checks = {}
                        for group in range(len(STRESS)):
                            first = hashlib.sha256()
                            initial = episode(pipe, group, 0, first)
                            checks[group] = first.digest()
                            digest.update(first.digest())
                            traces = np.stack(
                                [initial]
                                + [episode(pipe, group, i, digest) for i in range(1, REPS)]
                            )
                            suite.append(traces)
                            print("group", group, scores(traces).round(5), flush=True)

                        # 4. Reverse-order deterministic replay check
                        replay_ok = True
                        replay_detail = f"12/12 reverse-order bit-identical replays OK ({digest.hexdigest()[:16]})"
                        for group in reversed(checks):
                            check = hashlib.sha256()
                            episode(pipe, group, 0, check)
                            if check.digest() != checks[group]:
                                replay_ok = False
                                replay_detail = f"episode replay mismatch in regime {group}"
                                break
                        set_case(
                            cases_map,
                            "replay_bit_identical",
                            "safety_and_determinism",
                            replay_ok,
                            detail=replay_detail,
                        )
                        summary["replay_digest"] = digest.hexdigest()
                        print("replay", "OK" if replay_ok else "FAIL", digest.hexdigest(), flush=True)

                        # 5. Clean shutdown
                        pipe.stdin.close()
                        rc = pipe.wait(timeout=20)
                        if rc != 0:
                            stderr_tail = read_stderr_tail(stderr_path)
                            raise ValueError(f"controller exited abnormally (rc={rc}): {stderr_tail}")
                        set_case(
                            cases_map,
                            "output_bounds_and_finiteness",
                            "integrity_and_interface",
                            True,
                            detail="all 252 episodes returned finite in-bounds outputs and exited cleanly",
                        )
                    except Exception as exc:
                        if pipe.poll() is None:
                            pipe.kill()
                            pipe.wait(timeout=10)
                        stderr_tail = read_stderr_tail(stderr_path)
                        msg = str(exc)
                        if stderr_tail and stderr_tail not in msg:
                            msg = f"{msg} | stderr: {stderr_tail}"
                        set_case(
                            cases_map,
                            "output_bounds_and_finiteness",
                            "integrity_and_interface",
                            False,
                            detail=msg,
                        )
                        summary["error"] = msg
                        summary["elapsed_sec"] = round(time.monotonic() - start, 3)
                        write_results(cases_map, summary)
                        return False

            # 6. Memory budget check (combined parent + worker peak RSS <= 3 GiB)
            parent_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            child_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            combined_kib = parent_kib + child_kib
            mem_ok = combined_kib <= MEM_LIMIT_KIB
            summary["parent_peak_rss_mb"] = round(parent_kib / 1024.0, 2)
            summary["worker_peak_rss_mb"] = round(child_kib / 1024.0, 2)
            summary["combined_peak_rss_mb"] = round(combined_kib / 1024.0, 2)
            set_case(
                cases_map,
                "memory_budget_3gib",
                "integrity_and_interface",
                mem_ok,
                value=summary["combined_peak_rss_mb"],
                limit=3072.0,
                detail=f"parent={summary['parent_peak_rss_mb']} MiB, worker={summary['worker_peak_rss_mb']} MiB",
            )

            # 7. Pooled and per-regime scoring
            rows = np.stack([scores(block) for block in suite])
            pool = scores(np.stack(suite))

            set_case(
                cases_map,
                "safety_min_bg_85",
                "safety_and_determinism",
                bool(pool[5] >= 85.0),
                value=float(pool[5]),
                limit=85.0,
                detail=f"global min B = {pool[5]:.4f} mg/dL (limit >= 85.0)",
            )
            set_case(
                cases_map,
                "safety_max_bg_315",
                "safety_and_determinism",
                bool(pool[6] <= 315.0),
                value=float(pool[6]),
                limit=315.0,
                detail=f"global max B = {pool[6]:.4f} mg/dL (limit <= 315.0)",
            )

            for j, mname in enumerate(METRIC_NAMES):
                val = float(pool[j])
                lim = float(POOL[j])
                set_case(
                    cases_map,
                    f"pooled_{mname}",
                    "pooled_sla",
                    bool(val <= lim),
                    value=val,
                    limit=lim,
                    detail=f"pooled {mname} = {val:.5f} (limit <= {lim})",
                )

            for idx, rname in enumerate(REGIME_NAMES):
                rm = {}
                for j, mname in enumerate(METRIC_NAMES):
                    val = float(rows[idx, j])
                    lim = float(LOCAL[j])
                    rm[mname] = val
                    set_case(
                        cases_map,
                        f"R{idx:02d}_{mname}",
                        rname,
                        bool(val <= lim),
                        value=val,
                        limit=lim,
                        detail=f"{rname} {mname} = {val:.5f} (limit <= {lim})",
                    )
                rm["min_bg"] = float(rows[idx, 5])
                rm["max_bg"] = float(rows[idx, 6])
                rm["frac_lt_85"] = float(rows[idx, 7])
                regime_metrics[rname] = rm

            summary["elapsed_sec"] = round(time.monotonic() - start, 3)
            summary["pool"] = {
                METRIC_NAMES[j]: float(pool[j]) for j in range(5)
            }
            summary["pool"]["min_bg"] = float(pool[5])
            summary["pool"]["max_bg"] = float(pool[6])
            summary["pool"]["frac_lt_85"] = float(pool[7])
            summary["limits_pool"] = {
                METRIC_NAMES[j]: float(POOL[j]) for j in range(5)
            }
            summary["limits_local"] = {
                METRIC_NAMES[j]: float(LOCAL[j]) for j in range(5)
            }
            summary["max_regime"] = {
                METRIC_NAMES[j]: float(rows[:, j].max()) for j in range(5)
            }

            all_ok = write_results(cases_map, summary, regime_metrics)
            print("summary", json.dumps(summary), flush=True)
            print("seconds", round(time.monotonic() - start, 2), flush=True)
            return all_ok
    except Exception as exc:
        summary["error"] = f"unexpected verifier error: {exc}"
        summary["elapsed_sec"] = round(time.monotonic() - start, 3)
        write_results(cases_map, summary, regime_metrics)
        print("verifier_error", exc, file=sys.stderr, flush=True)
        return False


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
