"""Authoritative blind hidden evaluator for BME-Bench T09_BRB heated continuum probe."""
import hashlib
import json
import math
import os
import pickle
import pwd
import resource
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

# Ensure evaluator imports clean baseline wbc & libwbc from /opt/rig!
RIG_DIR = "/opt/rig"
os.environ["WBC_LIB"] = os.path.join(RIG_DIR, "cpp", "build", "libwbc.so")
sys.path.insert(0, RIG_DIR)

from wbc.cosserat import CosseratRobot  # noqa: E402
from wbc.runtime import Firmware, Frame, RATE, LIMIT, P as N_BUS  # noqa: E402

R = RATE.copy()
C_LIM = LIMIT.copy()
MEM_LIMIT_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB combined RAM/AS limit

THRESH_POOLED = {
    "backbone": 0.11,
    "tracking": 0.439,
    "sleeve": 0.65,
    "jerk": 0.0355,
    "temp": 0.895,
    "aiming": 0.484,
}
THRESH_RUN = {
    "backbone": 0.139,
    "tracking": 0.64,
    "sleeve": 0.98,
    "jerk": 0.0478,
    "temp": 1.02,
    "aiming": 1.055,
}
PER_TICK_LIMITS = {
    "trim_ratio": 1.02,
    "d_ratio": 0.76,
    "c_ratio": 0.87,
    "tol_mm": 1e-7,
    "S_min": 4.93,
    "D_max": 68.0,
    "W_max": 73.5,
    "tip_scored_max": 1.745,
    "drive_tol_mm": 1e-10,
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_scenarios(bin_path):
    array_keys = [
        ("b", np.float64),
        ("gain", np.float64),
        ("response", np.float64),
        ("bench_q", np.float64),
        ("bench_xyz", np.float64),
        ("F_lat", np.float64),
        ("goals", np.float64),
        ("axes", np.float64),
        ("sleeves", np.float64),
        ("zones", np.float64),
        ("marker_noise", np.float64),
        ("drop", np.uint8),
    ]
    scenarios = []
    with open(bin_path, "rb") as f:
        magic = f.read(4)
        if magic != b"B118":
            raise RuntimeError("Invalid scenarios.bin magic")
        (n_runs,) = struct.unpack("<I", f.read(4))
        for _ in range(n_runs):
            (mlen,) = struct.unpack("<I", f.read(4))
            meta = json.loads(f.read(mlen).decode("utf-8"))
            sc = dict(meta)
            for k, dt in array_keys:
                (nbytes,) = struct.unpack("<Q", f.read(8))
                raw = f.read(nbytes)
                arr = np.frombuffer(raw, dtype=dt).reshape(meta["shapes"][k]).copy()
                sc[k] = arr.astype(bool) if k == "drop" else arr
            scenarios.append(sc)
    return scenarios


def min_seg_dist(P, center):
    a = P[:-1]
    b = P[1:]
    ab = b - a
    denom = np.sum(ab * ab, axis=1)
    t = np.where(denom > 0.0, np.sum((center - a) * ab, axis=1) / np.maximum(denom, 1e-30), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, None] * ab
    d = np.linalg.norm(proj - center[None, :], axis=1)
    return float(np.min(d))


def apply_guide_and_reactions(e_new, z_new, m_new, gain, r_old, T_old, D_old):
    x = e_new - m_new
    u = gain * (0.45 * e_new + 0.55 * z_new)
    q = u.copy()
    E0, E1 = e_new[1:3], e_new[4:6]
    X0, X1, X2 = x[1:3], x[4:6], x[7:9]
    J0 = np.array([-E0[1], E0[0]])
    J1 = np.array([-E1[1], E1[0]])
    q[1:3] = u[1:3] - 0.145 * X0
    q[4:6] = u[4:6] - 0.145 * X1 - 0.21 * J0 - x[0] * np.array([0.027, -0.020])
    q[7:9] = u[7:9] - 0.145 * X2 + 0.24 * J1 - 0.11 * E0 - x[3] * np.array([-0.025, 0.028])
    for j in (0, 1):
        r_perm = np.array([r_old[j, 2], r_old[j, 0], r_old[j, 1]])
        q[3 * j : 3 * j + 3] -= np.array([0.12, 0.035, 0.035]) * np.clip(r_perm, -3.0, 3.0)
        q[3 * j] -= 0.62 * T_old[j] + 0.006 * min(D_old[j], 80.0)
    return q


def send_msg(fd, obj):
    raw = pickle.dumps(obj, protocol=4)
    hdr = struct.pack("<Q", len(raw))
    mv = memoryview(hdr + raw)
    sent = 0
    while sent < len(mv):
        n = os.write(fd, mv[sent:])
        if n <= 0:
            raise BrokenPipeError("pipe write failed")
        sent += n


def recv_msg(fd):
    hdr = b""
    while len(hdr) < 8:
        chunk = os.read(fd, 8 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    (n,) = struct.unpack("<Q", hdr)
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = os.read(fd, n - got)
        if not chunk:
            raise EOFError("pipe read EOF")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return pickle.loads(buf)


def sample_tree_rss_bytes(root_pid):
    """Sum VmRSS across root_pid and all its descendant processes via /proc."""
    children = {}
    rss_kb = {}
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                with open(f"/proc/{pid}/status", "r") as f:
                    ppid = None
                    rss = 0
                    for line in f:
                        if line.startswith("PPid:"):
                            ppid = int(line.split()[1])
                        elif line.startswith("VmRSS:"):
                            rss = int(line.split()[1])
                    if ppid is not None:
                        children.setdefault(ppid, []).append(pid)
                        rss_kb[pid] = rss
            except OSError:
                continue
    except OSError:
        return 0
    total_kb = 0
    stack = [root_pid]
    seen = set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        total_kb += rss_kb.get(p, 0)
        stack.extend(children.get(p, ()))
    return total_kb * 1024


def prepare_staging(workspace_dir, worker_src):
    """Validate candidate sources and stage a clean isolated copy."""
    errors = []
    wbc_dir = os.path.join(workspace_dir, "wbc")
    if os.path.islink(wbc_dir) or not os.path.isdir(wbc_dir):
        return None, ["workspace/wbc missing or is a symlink"]

    req_files = ["cosserat.py", "control_node.py"]
    for rf in req_files:
        p = os.path.join(wbc_dir, rf)
        ref = os.path.join(RIG_DIR, "wbc", rf)
        if not os.path.exists(p):
            errors.append(f"missing required file wbc/{rf}")
            continue
        if os.path.islink(p) or not os.path.isfile(p):
            errors.append(f"wbc/{rf} must be a regular file (no symlinks)")
            continue
        if sha256_file(p) == sha256_file(ref):
            errors.append(f"wbc/{rf} is unchanged from starter workspace")

    # Check every entry directly in workspace/wbc for symlinks
    extra_py = []
    for name in sorted(os.listdir(wbc_dir)):
        full = os.path.join(wbc_dir, name)
        if os.path.islink(full):
            errors.append(f"symlink disallowed in wbc/: {name}")
            continue
        if name.endswith(".py") and os.path.isfile(full):
            if name not in ("__init__.py", "config.py", "runtime.py"):
                extra_py.append(name)

    if errors:
        return None, errors

    stage = tempfile.mkdtemp(prefix="wbc_eval_")
    os.chmod(stage, 0o755)
    stage_wbc = os.path.join(stage, "wbc")
    stage_cpp = os.path.join(stage, "cpp", "build")
    os.makedirs(stage_wbc, mode=0o755, exist_ok=True)
    os.makedirs(stage_cpp, mode=0o755, exist_ok=True)

    # Clean immutable runtime/config/__init__, compiled libwbc.so, and coefficients.bin from /opt/rig
    for fixed in ("__init__.py", "config.py", "runtime.py"):
        dst = os.path.join(stage_wbc, fixed)
        shutil.copyfile(os.path.join(RIG_DIR, "wbc", fixed), dst)
        os.chmod(dst, 0o644)
    shutil.copyfile(os.path.join(RIG_DIR, "cpp", "build", "libwbc.so"), os.path.join(stage_cpp, "libwbc.so"))
    os.chmod(os.path.join(stage_cpp, "libwbc.so"), 0o755)
    shutil.copyfile(os.path.join(RIG_DIR, "coefficients.bin"), os.path.join(stage, "coefficients.bin"))
    os.chmod(os.path.join(stage, "coefficients.bin"), 0o644)

    # Copy candidate regular .py modules only
    for name in extra_py:
        dst = os.path.join(stage_wbc, name)
        shutil.copyfile(os.path.join(wbc_dir, name), dst)
        os.chmod(dst, 0o644)

    # Copy worker harness into staging dir (outside wbc/) so nobody can execute it while /tests is chmod 700
    worker_dst = os.path.join(stage, "_eval_worker.py")
    shutil.copyfile(worker_src, worker_dst)
    os.chmod(worker_dst, 0o644)

    return stage, []


def spawn_worker(stage_dir):
    """Spawn unprivileged single-thread-BLAS 2-CPU 3-GiB-AS worker communicating over private pipes."""
    try:
        pw = pwd.getpwnam("nobody")
        uid, gid = pw.pw_uid, pw.pw_gid
    except KeyError:
        uid, gid = 65534, 65534

    p2c_r, p2c_w = os.pipe()
    c2p_r, c2p_w = os.pipe()

    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "PYTHONPATH": stage_dir,
        "WBC_LIB": os.path.join(stage_dir, "cpp", "build", "libwbc.so"),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    def preexec():
        # Restrict CPU affinity to 2 CPUs
        try:
            cpus = sorted(os.sched_getaffinity(0))
            if len(cpus) > 2:
                os.sched_setaffinity(0, cpus[:2])
        except OSError:
            pass
        # Restrict address space to 3 GiB
        try:
            resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT_BYTES, MEM_LIMIT_BYTES))
        except (ValueError, OSError):
            pass
        # Drop privileges to unprivileged user
        if os.geteuid() == 0:
            os.setgroups([])
            os.setgid(gid)
            os.setuid(uid)

    proc = subprocess.Popen(
        [sys.executable, "-I", os.path.join(stage_dir, "_eval_worker.py"), "--rx-fd", str(p2c_r), "--tx-fd", str(c2p_w)],
        cwd=stage_dir,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(p2c_r, c2p_w),
        preexec_fn=preexec,
    )
    os.close(p2c_r)
    os.close(c2p_w)
    return proc, p2c_w, c2p_r


def write_results(log_dir, results, reward):
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(log_dir, "reward.txt"), "w") as f:
        f.write(f"{reward:.1f}\n")


def main():
    t_start = time.time()
    workspace_dir = os.environ.get("EVAL_WORKSPACE", "/workspace")
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.environ.get("EVAL_LOG_DIR", "/logs/verifier")
    scenarios_path = os.path.join(tests_dir, "scenarios.bin")
    worker_src = os.path.join(tests_dir, "worker.py")

    cases = []
    families = {}
    stage_dir = None
    proc = None
    tx_fd = None
    rx_fd = None

    def add_case(name, family, passed, details):
        cases.append({"name": name, "family": family, "passed": bool(passed), "details": details})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    try:
        # Stage 1: Source & integration checks
        stage_dir, stage_errors = prepare_staging(workspace_dir, worker_src)
        if stage_errors:
            add_case("source_staging_and_modifications", "integration_contract", False, {"errors": stage_errors})
            res = {
                "counts": {"total": 1, "pass": 0, "fail": 1},
                "families": families,
                "cases": cases,
                "elapsed_sec": round(time.time() - t_start, 3),
            }
            write_results(log_dir, res, 0.0)
            return
        add_case("source_staging_and_modifications", "integration_contract", True, {"ok": True})

        scenarios = load_scenarios(scenarios_path)
        fw = Firmware()
        proc, tx_fd, rx_fd = spawn_worker(stage_dir)

        init_resp = recv_msg(rx_fd)
        if not init_resp or init_resp.get("status") != "ready":
            add_case(
                "worker_init_and_signatures",
                "integration_contract",
                False,
                {"response": init_resp},
            )
            raise RuntimeError(f"worker init failed: {init_resp}")
        add_case("worker_init_and_signatures", "integration_contract", True, {"ok": True})

        sq_pooled = {k: [] for k in THRESH_POOLED}
        peak_rss = 0
        mem_ok = True
        worker_err = None

        for sc in scenarios:
            run_idx = sc["run_idx"]
            fam = sc["family"]
            n_ticks = sc["n_ticks"]
            weight = float(sc["weight"])

            send_msg(tx_fd, {"cmd": "start_run"})
            sr = recv_msg(rx_fd)
            if not sr or sr.get("status") != "ok":
                worker_err = f"start_run {run_idx} failed: {sr}"
                add_case(f"run_{run_idx:02d}_{fam}", fam, False, {"error": worker_err})
                break

            true_rob = CosseratRobot.real(
                tip_load=(0.0, 0.0, -weight),
                distributed_load=(0.0, 0.0, -1.0),
                steps=40,
                pps=10,
            )

            c = np.zeros(9)
            l = np.zeros(9)
            e = np.zeros(9)
            z = np.zeros(9)
            m = np.zeros(9)
            r = np.zeros((2, 3))
            a = np.zeros((2, 3))
            W = np.zeros(2)
            H = np.zeros(2)
            T = np.zeros(2)
            D = np.zeros(2)

            true_rob.set_loads((float(sc["F_lat"][0, 0]), float(sc["F_lat"][0, 1]), -weight), (0.0, 0.0, -1.0))
            P = true_rob.shape(np.zeros(9), warm=False)[0] * 1000.0

            d_hist = []
            sq_run = {k: [] for k in THRESH_RUN}
            violations = []
            max_drive_err = 0.0
            max_trim_ratio = 0.0
            max_d_ratio = 0.0
            max_c_ratio = 0.0
            max_tip_scored = 0.0
            S_min = 1e9
            aborted = False

            for k in range(n_ticks):
                rss = sample_tree_rss_bytes(proc.pid)
                if rss > peak_rss:
                    peak_rss = rss
                if rss > MEM_LIMIT_BYTES:
                    mem_ok = False
                    violations.append(f"k={k}:rss_exceeded:{rss}")

                markers = P[[10, 20, 30]].copy() + sc["marker_noise"][k]
                if sc["drop"][k, 0]:
                    markers[0, :] = np.nan
                if sc["drop"][k, 1]:
                    markers[1, :] = np.nan
                prior = fw.predict(e)

                frame_dict = {
                    "k": k,
                    "command": c,
                    "encoder": e,
                    "response": sc["response"],
                    "weight": weight,
                    "markers": markers,
                    "prior": prior,
                    "goals": np.tile(sc["goals"][k], (N_BUS, 1)),
                    "zones": np.tile(sc["zones"][k], (N_BUS, 1, 1)),
                    "bench_q": sc["bench_q"],
                    "bench_xyz": sc["bench_xyz"],
                    "axis": sc["axes"][k],
                    "sleeves": sc["sleeves"][k],
                }
                send_msg(tx_fd, {"cmd": "step", "frame": frame_dict})
                resp = recv_msg(rx_fd)
                if not resp or resp.get("status") != "ok":
                    worker_err = f"run {run_idx} tick {k}: {resp}"
                    violations.append(worker_err)
                    aborted = True
                    break

                corr = resp["corr"]
                trim = resp["trim"]
                reported_drive = resp["drive"]
                B = prior + corr

                # Evaluator independently computes Firmware.drive(frame, B)
                eval_frame = Frame(
                    k=k,
                    command=c,
                    encoder=e,
                    response=sc["response"],
                    weight=weight,
                    markers=markers,
                    prior=prior,
                    goals=frame_dict["goals"],
                    zones=frame_dict["zones"],
                    bench_q=sc["bench_q"],
                    bench_xyz=sc["bench_xyz"],
                    axis=sc["axes"][k],
                    sleeves=sc["sleeves"][k],
                )
                expected_drive = fw.drive(eval_frame, B)
                drive_err = float(np.max(np.abs(reported_drive - expected_drive)))
                max_drive_err = max(max_drive_err, drive_err)
                if drive_err > PER_TICK_LIMITS["drive_tol_mm"]:
                    violations.append(f"k={k}:drive_mismatch:{drive_err:.3e}")

                d = expected_drive + trim
                c_new = c + d

                max_trim_ratio = max(max_trim_ratio, float(np.max(np.abs(trim) / R)))
                max_d_ratio = max(max_d_ratio, float(np.max(np.abs(d) / R)))
                max_c_ratio = max(max_c_ratio, float(np.max(np.abs(c_new) / C_LIM)))

                if np.any(np.abs(trim) > PER_TICK_LIMITS["trim_ratio"] * R + PER_TICK_LIMITS["tol_mm"]):
                    violations.append(f"k={k}:trim_limit")
                if np.any(np.abs(d) > PER_TICK_LIMITS["d_ratio"] * R + PER_TICK_LIMITS["tol_mm"]):
                    violations.append(f"k={k}:d_limit")
                if np.any(np.abs(c_new) > PER_TICK_LIMITS["c_ratio"] * C_LIM + PER_TICK_LIMITS["tol_mm"]):
                    violations.append(f"k={k}:c_limit")

                # Diagnostic clamp within nominal travel/speed limits if submission exceeded installed limits
                d_sim = np.clip(d, -R, R)
                c_sim = np.clip(c + d_sim, -C_LIM, C_LIM)

                l_new = 0.52 * l + 0.48 * c
                e_new = e + sc["response"] * (l_new - e)
                z_new = np.clip(z, e_new - sc["b"], e_new + sc["b"])
                m_new = 0.86 * m + 0.14 * e_new
                q_eff = apply_guide_and_reactions(e_new, z_new, m_new, sc["gain"], r, T, D)

                true_rob.set_loads(
                    (float(sc["F_lat"][k + 1, 0]), float(sc["F_lat"][k + 1, 1]), -weight),
                    (0.0, 0.0, -1.0),
                )
                P_new = true_rob.shape(q_eff * 0.001, warm=False)[0] * 1000.0

                r_new = np.zeros((2, 3))
                a_new = np.zeros((2, 3))
                L = np.zeros(2)
                G = np.zeros(2)
                H_new = np.zeros(2)
                for j in (0, 1):
                    nj = 10 * (j + 1)
                    r_new[j] = P_new[nj] - sc["sleeves"][k, j] - a[j]
                    a_new[j] = a[j] + 0.16 * r_new[j]
                    L[j] = float(np.dot(r_new[j], r_new[j]))
                    G[j] = min_seg_dist(P_new, sc["zones"][k, j, :3]) - sc["zones"][k, j, 3]
                    H_new[j] = 0.71 * H[j] + 0.29 * (math.exp((8.0 - max(0.0, G[j])) / 3.0) + 0.105 * L[j])
                W_new = W + L
                T_new = np.array([
                    0.80 * T[0] + 0.02 * T[1] + 0.18 * H_new[0],
                    0.80 * T[1] + 0.02 * T[0] + 0.18 * H_new[1],
                ])
                D_new = D + (np.maximum(0.0, T_new - 0.55) / 0.45) ** 2
                S = G - 0.035 * D_new
                S_min = min(S_min, float(np.min(S)))

                if np.any(S < PER_TICK_LIMITS["S_min"]):
                    violations.append(f"k={k}:S={np.min(S):.4f}")
                if np.any(D_new > PER_TICK_LIMITS["D_max"]):
                    violations.append(f"k={k}:D={np.max(D_new):.3f}")
                if np.any(W_new > PER_TICK_LIMITS["W_max"]):
                    violations.append(f"k={k}:W={np.max(W_new):.3f}")

                if k >= sc["n_approach"]:
                    tip_err = float(np.linalg.norm(P_new[30] - sc["goals"][k]))
                    max_tip_scored = max(max_tip_scored, tip_err)
                    if tip_err > PER_TICK_LIMITS["tip_scored_max"]:
                        violations.append(f"k={k}:tip={tip_err:.4f}")
                    sq_run["backbone"].append(float(np.mean(np.sum((B[1:] - P[1:]) ** 2, axis=1))))
                    sq_run["tracking"].append(tip_err ** 2)
                    sq_run["sleeve"].append(0.5 * (L[0] + L[1]))
                    jk = (d - 2.0 * d_hist[-1] + d_hist[-2]) / R
                    sq_run["jerk"].append(float(np.mean(jk ** 2)))
                    sq_run["temp"].append(0.5 * (T_new[0] ** 2 + T_new[1] ** 2))
                    ch = P_new[30] - P_new[25]
                    V = ch / np.linalg.norm(ch)
                    sq_run["aiming"].append(float((30.0 * np.linalg.norm(V - sc["axes"][k])) ** 2))

                d_hist.append(d.copy())
                c, l, e, z, m, r, a, W, H, T, D, P = (
                    c_sim, l_new, e_new, z_new, m_new, r_new, a_new, W_new, H_new, T_new, D_new, P_new
                )

            if aborted:
                add_case(f"run_{run_idx:02d}_{fam}", fam, False, {"aborted": True, "violations": violations[:10]})
                break

            rms_run = {k: float(np.sqrt(np.mean(v))) for k, v in sq_run.items()}
            for k in sq_pooled:
                sq_pooled[k].extend(sq_run[k])

            rms_fails = [f"{k}={rms_run[k]:.5f}>{THRESH_RUN[k]}" for k in THRESH_RUN if rms_run[k] > THRESH_RUN[k]]
            run_passed = (len(violations) == 0 and len(rms_fails) == 0)
            add_case(
                f"run_{run_idx:02d}_{fam}",
                fam,
                run_passed,
                {
                    "n_scored": sc["n_scored"],
                    "rms": {k: round(v, 6) for k, v in rms_run.items()},
                    "W_max": round(float(np.max(W)), 4),
                    "D_max": round(float(np.max(D)), 4),
                    "S_min": round(float(S_min), 4),
                    "max_tip_scored": round(float(max_tip_scored), 5),
                    "max_trim_ratio": round(float(max_trim_ratio), 5),
                    "max_d_ratio": round(float(max_d_ratio), 5),
                    "max_c_ratio": round(float(max_c_ratio), 5),
                    "max_drive_err": float(max_drive_err),
                    "rms_fails": rms_fails,
                    "violation_count": len(violations),
                    "first_violations": violations[:5],
                },
            )

        # Clean shutdown of worker and stdout/exit audit
        try:
            send_msg(tx_fd, {"cmd": "quit"})
        except OSError:
            pass
        os.close(tx_fd)
        tx_fd = None
        os.close(rx_fd)
        rx_fd = None
        out_bytes, err_bytes = proc.communicate(timeout=15)
        exit_ok = proc.returncode == 0
        stdout_ok = len(out_bytes) == 0

        add_case(
            "worker_stdout_exit_and_memory",
            "integration_contract",
            bool(exit_ok and stdout_ok and mem_ok and worker_err is None),
            {
                "returncode": proc.returncode,
                "stdout_bytes": len(out_bytes),
                "stdout_preview": out_bytes[:200].decode("utf-8", errors="replace"),
                "stderr_preview": err_bytes[:400].decode("utf-8", errors="replace"),
                "peak_rss_mb": round(peak_rss / (1024 * 1024), 2),
                "mem_limit_mb": round(MEM_LIMIT_BYTES / (1024 * 1024), 2),
                "worker_err": worker_err,
            },
        )

        # Pooled SLA checks across all 14 runs
        all_14_ran = len(sq_pooled["backbone"]) == sum(s["n_scored"] for s in scenarios)
        pooled_metrics = {}
        pooled_headroom = {}
        if all_14_ran:
            for k, lim in THRESH_POOLED.items():
                val = float(np.sqrt(np.mean(sq_pooled[k])))
                pooled_metrics[k] = round(val, 6)
                pooled_headroom[k] = round(100.0 * (1.0 - val / lim), 2)
                add_case(
                    f"pooled_{k}",
                    "pooled_slas",
                    val <= lim,
                    {"value": round(val, 6), "limit": lim, "headroom_pct": pooled_headroom[k]},
                )
        else:
            add_case(
                "pooled_incomplete",
                "pooled_slas",
                False,
                {"scored_ticks_completed": len(sq_pooled["backbone"])},
            )

        total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        results = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": families,
            "pooled_metrics": pooled_metrics,
            "pooled_headroom_pct": pooled_headroom,
            "peak_rss_mb": round(peak_rss / (1024 * 1024), 2),
            "elapsed_sec": round(time.time() - t_start, 3),
            "cases": cases,
        }
        write_results(log_dir, results, reward)

    except Exception as exc:
        add_case("evaluator_exception", "integration_contract", False, {"error": str(exc)})
        total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = total - n_pass
        results = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": families,
            "cases": cases,
            "elapsed_sec": round(time.time() - t_start, 3),
        }
        write_results(log_dir, results, 0.0)
    finally:
        if tx_fd is not None:
            try:
                os.close(tx_fd)
            except OSError:
                pass
        if rx_fd is not None:
            try:
                os.close(rx_fd)
            except OSError:
                pass
        if proc is not None and proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        if stage_dir and os.path.isdir(stage_dir):
            shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
