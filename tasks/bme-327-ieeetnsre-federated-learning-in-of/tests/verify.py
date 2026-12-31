"""Blind independent verifier for the Forearm HD-sEMG FL benchmark.

Strictly implements all interface, integrity, isolation, safety, and quantitative
requirements from /workspace/CONTRACT.md.
"""
import ast
import hashlib
import json
import os
import pickle
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_core as sc

WORKSPACE = "/workspace"
RESULTS_PATH = "/logs/verifier/results.json"
REWARD_PATH = "/logs/verifier/reward.txt"

# Frozen byte-prefix hashes strictly from environment/ sources
COST_FUNCS_LEN = 702
COST_FUNCS_SHA256 = "7aa3f40688881a45ac3539b9401c1a70d341307c39f382bdc1271021590ee7ec"

CLIENT_PREFIX_LEN = 1005
CLIENT_PREFIX_SHA256 = "ac39b31ec86d69893597c96d33439f8810ccf5dc89edd1122cdfab64c1edc4ea"

SERVER_PREFIX_LEN = 334
SERVER_PREFIX_SHA256 = "de4a0d594c5a7e1a474e5a0e6ad04451898589a29b61243803ba8168b3e81923"

MAX_SUITE_SEC = 560.0
MAX_TOTAL_MEM_MIB = 3072.0
CALL_TIMEOUT_SEC = 45.0
N_COHORTS_PER_REGIME = 4
MASTER_SEED = 20260731


def read_self_vmhwm_kib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def snapshot_workspace():
    snap = {}
    for root, dirs, files in os.walk(WORKSPACE):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for fn in sorted(files):
            if fn.endswith(".pyc"):
                continue
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, WORKSPACE)
            st = os.stat(p)
            snap[rel] = (st.st_size, int(st.st_mtime_ns))
    return snap


class WorkerProc:
    """Manages one isolated subprocess worker with dedicated binary pipes."""

    def __init__(self, role, name, base_tmp):
        self.role = role
        self.name = name
        self.tmp_dir = os.path.join(base_tmp, name)
        os.makedirs(self.tmp_dir, exist_ok=True)

        p2c_r, p2c_w = os.pipe()
        c2p_r, c2p_w = os.pipe()
        self.w_fd = p2c_w
        self.r_fd = c2p_r
        self.peak_kib = 0

        env = os.environ.copy()
        env["TMPDIR"] = self.tmp_dir
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""

        worker_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
        self.proc = subprocess.Popen(
            [sys.executable, worker_py, role, str(p2c_r), str(c2p_w)],
            pass_fds=(p2c_r, c2p_w),
            cwd=WORKSPACE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        os.close(p2c_r)
        os.close(c2p_w)

        init_resp = self._recv(timeout=30.0)
        if not init_resp or not init_resp.get("ok"):
            err = init_resp.get("error", "startup failed") if init_resp else "no startup response"
            raise RuntimeError(f"Worker {self.name} failed to start: {err}")
        self.peak_kib = max(self.peak_kib, int(init_resp.get("vmhwm_kib", 0)))

    def _send(self, obj):
        body = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        buf = struct.pack("!Q", len(body)) + body
        mv = memoryview(buf)
        sent = 0
        total = len(mv)
        while sent < total:
            sent += os.write(self.w_fd, mv[sent:])

    def _recv_exact(self, n, deadline):
        chunks = []
        rem = n
        while rem > 0:
            wait = deadline - time.monotonic()
            if wait <= 0:
                raise TimeoutError(f"Worker {self.name} timed out")
            rlist, _, _ = select.select([self.r_fd], [], [], wait)
            if not rlist:
                raise TimeoutError(f"Worker {self.name} timed out")
            data = os.read(self.r_fd, rem)
            if not data:
                raise EOFError(f"Worker {self.name} closed pipe unexpectedly")
            chunks.append(data)
            rem -= len(data)
        return b"".join(chunks)

    def _recv(self, timeout=CALL_TIMEOUT_SEC):
        deadline = time.monotonic() + timeout
        hdr = self._recv_exact(8, deadline)
        (size,) = struct.unpack("!Q", hdr)
        body = self._recv_exact(size, deadline)
        return pickle.loads(body)

    def call(self, req, timeout=CALL_TIMEOUT_SEC):
        self._send(req)
        resp = self._recv(timeout=timeout)
        self.peak_kib = max(self.peak_kib, int(resp.get("vmhwm_kib", 0)))
        return resp

    def close(self):
        try:
            if self.proc.poll() is None:
                self._send({"cmd": "shutdown"})
                try:
                    resp = self._recv(timeout=5.0)
                    if resp:
                        self.peak_kib = max(self.peak_kib, int(resp.get("vmhwm_kib", 0)))
                except Exception:
                    pass
                self.proc.wait(timeout=5.0)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=3.0)
            except Exception:
                pass
        finally:
            for fd in (self.r_fd, self.w_fd):
                try:
                    os.close(fd)
                except Exception:
                    pass
            try:
                if self.proc.stdout:
                    self.proc.stdout.close()
                if self.proc.stderr:
                    self.proc.stderr.close()
            except Exception:
                pass


def check_integrity_and_ast():
    """Verify frozen prefixes, cost_funcs.py exact bytes, and no method redefinition."""
    cases = []

    def add_case(cid, ok, detail):
        cases.append({"id": cid, "family": "F01_integrity_and_antibypass", "passed": bool(ok), "detail": detail})

    # 1. cost_funcs.py exact match
    cf_path = os.path.join(WORKSPACE, "cost_funcs.py")
    if os.path.isfile(cf_path):
        data = open(cf_path, "rb").read()
        h = hashlib.sha256(data).hexdigest()
        ok = (len(data) == COST_FUNCS_LEN and h == COST_FUNCS_SHA256)
        add_case("cost_funcs_unmodified", ok, f"len={len(data)} sha256={h[:16]}")
    else:
        add_case("cost_funcs_unmodified", False, "cost_funcs.py missing")

    # 2. fl_sim_client.py exact prefix through def train_model(self):
    cl_path = os.path.join(WORKSPACE, "fl_sim_client.py")
    cl_src = ""
    if os.path.isfile(cl_path):
        data = open(cl_path, "rb").read()
        pref = data[:CLIENT_PREFIX_LEN]
        h = hashlib.sha256(pref).hexdigest()
        ok = (len(data) >= CLIENT_PREFIX_LEN and h == CLIENT_PREFIX_SHA256)
        add_case("client_prefix_unmodified", ok, f"prefix_len={len(pref)} sha256={h[:16]}")
        try:
            cl_src = data.decode("utf-8")
        except Exception:
            cl_src = ""
    else:
        add_case("client_prefix_unmodified", False, "fl_sim_client.py missing")

    # 3. fl_sim_server.py exact prefix through def agg_local_weights(self):
    sv_path = os.path.join(WORKSPACE, "fl_sim_server.py")
    sv_src = ""
    if os.path.isfile(sv_path):
        data = open(sv_path, "rb").read()
        pref = data[:SERVER_PREFIX_LEN]
        h = hashlib.sha256(pref).hexdigest()
        ok = (len(data) >= SERVER_PREFIX_LEN and h == SERVER_PREFIX_SHA256)
        add_case("server_prefix_unmodified", ok, f"prefix_len={len(pref)} sha256={h[:16]}")
        try:
            sv_src = data.decode("utf-8")
        except Exception:
            sv_src = ""
    else:
        add_case("server_prefix_unmodified", False, "fl_sim_server.py missing")

    # 4. Anti-monkey-patch AST check: ensure Client/Server and frozen entry points not redefined
    def check_no_redef(src, class_name, frozen_methods):
        if not src:
            return False, "empty or unreadable source"
        try:
            tree = ast.parse(src)
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"
        class_defs = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name]
        if len(class_defs) != 1:
            return False, f"expected 1 {class_name} definition, found {len(class_defs)}"
        cdef = class_defs[0]
        method_counts = {}
        for item in cdef.body:
            if isinstance(item, ast.FunctionDef):
                method_counts[item.name] = method_counts.get(item.name, 0) + 1
        for fm in frozen_methods:
            if method_counts.get(fm, 0) != 1:
                return False, f"frozen method {fm} count={method_counts.get(fm, 0)}"
        # Check for top-level attribute assignment monkey-patching Client.execute_training_loop etc.
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name):
                        if tgt.value.id == class_name and tgt.attr in frozen_methods:
                            return False, f"monkey-patch assignment to {class_name}.{tgt.attr}"
        return True, "ast clean"

    ok_c, det_c = check_no_redef(cl_src, "Client", ("calculate_intended_vels", "execute_training_loop", "train_model"))
    add_case("client_no_bypass_redef", ok_c, det_c)
    ok_s, det_s = check_no_redef(sv_src, "Server", ("execute_FL_loop", "agg_local_weights"))
    add_case("server_no_bypass_redef", ok_s, det_s)

    # 5. Public smoke.py check
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    try:
        res = subprocess.run(
            [sys.executable, "smoke.py"],
            cwd=WORKSPACE,
            capture_output=True,
            text=True,
            timeout=30.0,
            env=env,
        )
        ok_sm = (res.returncode == 0 and "interfaces OK" in res.stdout)
        add_case(
            "public_smoke_passes",
            ok_sm,
            f"rc={res.returncode} stdout={res.stdout.strip()[:80]!r}",
        )
    except Exception as e:
        add_case("public_smoke_passes", False, f"exception: {e}")

    return cases


def main():
    t_start = time.monotonic()
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    cases = []
    families = {}
    base_tmp = tempfile.mkdtemp(prefix="bme327_verify_")
    workers = {}
    ws_before = snapshot_workspace()

    def record(cid, family, passed, detail="", metrics=None):
        entry = {
            "id": cid,
            "family": family,
            "passed": bool(passed),
            "detail": str(detail),
        }
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)

    try:
        # --- Family 1: Integrity & Anti-Bypass ---
        for c in check_integrity_and_ast():
            cases.append(c)

        # Spawn 17 isolated worker processes: 8 donors, 1 server, 8 test users
        spawn_ok = True
        spawn_err = ""
        try:
            for i in range(sc.N_DONORS):
                workers[f"donor_{i}"] = WorkerProc("client", f"donor_{i}", base_tmp)
            workers["server"] = WorkerProc("server", "server", base_tmp)
            for i in range(sc.N_TEST):
                workers[f"test_{i}"] = WorkerProc("client", f"test_{i}", base_tmp)
        except Exception as e:
            spawn_ok = False
            spawn_err = str(e)

        record("workers_spawned_isolated", "F01_integrity_and_antibypass", spawn_ok, spawn_err or "17 isolated workers ready")

        if spawn_ok:
            # Anti-bypass runtime spy check on real upstream call path
            rng_spy = np.random.default_rng(MASTER_SEED + 101)
            cfg0 = sc.build_regimes()[0]
            coh_spy = sc.gen_cohort(rng_spy, cfg0)
            s0, r0, p0 = sc.sim_calibration(rng_spy, coh_spy["donors"][0], cfg0)
            spy_c = workers["donor_0"].call(
                {
                    "cmd": "spy",
                    "s": s0,
                    "reference": r0,
                    "position": p0,
                    "prior": np.zeros((2, sc.N_CH), dtype=np.float64),
                }
            )
            record(
                "client_upstream_path_spy",
                "F01_integrity_and_antibypass",
                spy_c.get("ok", False),
                f"calls={spy_c.get('calls')} attrs={spy_c.get('attrs_ok')} err={spy_c.get('error', '')[:120]}",
            )
            if spy_c.get("ok") and spy_c.get("w") is not None:
                w_stack = np.stack([spy_c["w"]] * sc.N_DONORS, axis=0)
            else:
                w_stack = np.ones((sc.N_DONORS, 2, sc.N_CH), dtype=np.float64) * 0.1
            spy_s = workers["server"].call({"cmd": "spy", "weights": w_stack})
            record(
                "server_upstream_path_spy",
                "F01_integrity_and_antibypass",
                spy_s.get("ok", False),
                f"calls={spy_s.get('calls')} attrs={spy_s.get('attrs_ok')} err={spy_s.get('error', '')[:120]}",
            )

            # --- Family 2: Determinism, Statelessness, Order Independence & Boundaries ---
            # 2a. Donor statelessness & determinism across intervening unrelated call
            s1, r1, p1 = sc.sim_calibration(rng_spy, coh_spy["donors"][1], cfg0)
            resp_a = workers["donor_0"].call(
                {"cmd": "train", "s": s0, "reference": r0, "position": p0, "prior": np.zeros((2, sc.N_CH), dtype=np.float64)}
            )
            _ = workers["donor_0"].call(
                {"cmd": "train", "s": s1, "reference": r1, "position": p1, "prior": np.zeros((2, sc.N_CH), dtype=np.float64)}
            )
            resp_b = workers["donor_0"].call(
                {"cmd": "train", "s": s0, "reference": r0, "position": p0, "prior": np.zeros((2, sc.N_CH), dtype=np.float64)}
            )
            det_ok = (
                resp_a.get("ok")
                and resp_b.get("ok")
                and np.allclose(resp_a["w"], resp_b["w"], atol=1e-10, rtol=1e-10)
            )
            max_diff = (
                float(np.max(np.abs(resp_a["w"] - resp_b["w"])))
                if (resp_a.get("ok") and resp_b.get("ok"))
                else float("inf")
            )
            record(
                "determinism_and_statelessness_client",
                "F02_interface_determinism_isolation",
                det_ok,
                f"max_abs_diff={max_diff:.3e}",
            )

            # 2b. Evaluation order independence (forward vs reverse donor execution, stacked in donor order)
            donor_data = [sc.sim_calibration(rng_spy, d, cfg0) for d in coh_spy["donors"]]
            fwd_ws = [None] * sc.N_DONORS
            rev_ws = [None] * sc.N_DONORS
            order_ok = True
            for i in range(sc.N_DONORS):
                si, ri, pi = donor_data[i]
                rsp = workers[f"donor_{i}"].call(
                    {"cmd": "train", "s": si, "reference": ri, "position": pi, "prior": np.zeros((2, sc.N_CH), dtype=np.float64)}
                )
                if not rsp.get("ok"):
                    order_ok = False
                else:
                    fwd_ws[i] = rsp["w"]
            for i in reversed(range(sc.N_DONORS)):
                si, ri, pi = donor_data[i]
                rsp = workers[f"donor_{i}"].call(
                    {"cmd": "train", "s": si, "reference": ri, "position": pi, "prior": np.zeros((2, sc.N_CH), dtype=np.float64)}
                )
                if not rsp.get("ok"):
                    order_ok = False
                else:
                    rev_ws[i] = rsp["w"]
            if order_ok:
                g_fwd = workers["server"].call({"cmd": "agg", "weights": np.stack(fwd_ws, axis=0)})
                g_rev = workers["server"].call({"cmd": "agg", "weights": np.stack(rev_ws, axis=0)})
                order_ok = (
                    g_fwd.get("ok")
                    and g_rev.get("ok")
                    and np.allclose(g_fwd["w"], g_rev["w"], atol=1e-10, rtol=1e-10)
                )
                g_diff = (
                    float(np.max(np.abs(g_fwd["w"] - g_rev["w"])))
                    if (g_fwd.get("ok") and g_rev.get("ok"))
                    else float("inf")
                )
                G_ref = g_fwd["w"] if g_fwd.get("ok") else np.ones((2, sc.N_CH), dtype=np.float64) * 0.1
            else:
                g_diff = float("inf")
                G_ref = np.ones((2, sc.N_CH), dtype=np.float64) * 0.1
            record(
                "order_independence_donors_and_server",
                "F02_interface_determinism_isolation",
                order_ok,
                f"server_max_abs_diff={g_diff:.3e}",
            )

            # 2c. Boundary & numerical stability stress cases (strictly valid CONTRACT.md inputs)
            # Case 1: Multiple zero-valued dead contacts + saturated 2.5 contacts
            s_bd1 = s0.copy()
            s_bd1[[0, 15, 16, 31, 48, 63], :] = 0.0
            s_bd1[[5, 21, 37], :] = 2.5
            r_bd1 = workers["donor_0"].call(
                {"cmd": "train", "s": s_bd1, "reference": r0, "position": p0, "prior": np.zeros((2, sc.N_CH), dtype=np.float64)}
            )
            record(
                "boundary_zero_and_saturated_contacts",
                "F02_interface_determinism_isolation",
                r_bd1.get("ok", False),
                f"norm={r_bd1.get('norm', 0.0):.4f} err={r_bd1.get('error', '')[:120]}",
            )

            # Case 2: Extreme sensitivity scaling (low 0.35x and high 2.0x clipped to [0, 2.5])
            s_low = np.clip(s0 * 0.35, 0.0, 2.5)
            s_high = np.clip(s0 * 2.0, 0.0, 2.5)
            r_low = workers["donor_1"].call(
                {"cmd": "train", "s": s_low, "reference": r0, "position": p0, "prior": np.zeros((2, sc.N_CH), dtype=np.float64)}
            )
            r_high = workers["donor_2"].call(
                {"cmd": "train", "s": s_high, "reference": r0, "position": p0, "prior": np.zeros((2, sc.N_CH), dtype=np.float64)}
            )
            record(
                "boundary_extreme_sensitivity_scale",
                "F02_interface_determinism_isolation",
                r_low.get("ok", False) and r_high.get("ok", False),
                f"low_ok={r_low.get('ok')} high_ok={r_high.get('ok')}",
            )

            # Case 3: Purely rank-1 exact oblique guidance (zero error along oblique axis) during personalization
            e_sup = np.array([np.cos(0.73), np.sin(0.73)])
            e_perp = np.array([-np.sin(0.73), np.cos(0.73)])
            err_orig = r0 - p0
            p_rank1 = r0 - np.outer(e_perp, e_perp @ err_orig)
            r_rk1 = workers["test_0"].call(
                {"cmd": "train", "s": s0, "reference": r0, "position": p_rank1, "prior": G_ref.copy()}
            )
            record(
                "boundary_exact_rank1_oblique_guidance",
                "F02_interface_determinism_isolation",
                r_rk1.get("ok", False),
                f"norm={r_rk1.get('norm', 0.0):.4f} err={r_rk1.get('error', '')[:120]}",
            )

            # --- Main Hidden Suite: 12 Regimes x 4 Cohorts = 48 Cohorts ---
            regimes = sc.build_regimes()
            all_weights_ok = True
            weight_fail_msgs = []
            safety_violations = []
            max_speed_seen = 0.0
            max_x_seen = 0.0
            max_y_seen = 0.0
            regime_means = {}

            for r_idx, cfg in enumerate(regimes):
                r_name = cfg["name"]
                cohort_stats = {k: [] for k in sc.POOLED_CEIL}
                regime_aborted = False

                for c_idx in range(N_COHORTS_PER_REGIME):
                    # Deterministic independent PRNG per (regime, cohort)
                    seed_c = MASTER_SEED + 10000 * (r_idx + 1) + 100 * (c_idx + 1)
                    rng_c = np.random.default_rng(seed_c)
                    cohort = sc.gen_cohort(rng_c, cfg)

                    # 1. Donors train independently in slots donor_0..7 with zero prior
                    uploads = []
                    for d_idx, donor in enumerate(cohort["donors"]):
                        sd, rd, pd = sc.sim_calibration(rng_c, donor, cfg)
                        resp = workers[f"donor_{d_idx}"].call(
                            {
                                "cmd": "train",
                                "s": sd,
                                "reference": rd,
                                "position": pd,
                                "prior": np.zeros((2, sc.N_CH), dtype=np.float64),
                            }
                        )
                        if not resp.get("ok"):
                            all_weights_ok = False
                            weight_fail_msgs.append(f"{r_name}/c{c_idx}/d{d_idx}: {resp.get('error', '')[:100]}")
                            regime_aborted = True
                            break
                        uploads.append(resp["w"])
                    if regime_aborted:
                        break

                    uploads_arr = np.stack(uploads, axis=0)
                    spread_c = sc.compute_spread(uploads_arr)

                    # 2. Server aggregates 8 donor uploads in donor order
                    resp_g = workers["server"].call({"cmd": "agg", "weights": uploads_arr})
                    if not resp_g.get("ok"):
                        all_weights_ok = False
                        weight_fail_msgs.append(f"{r_name}/c{c_idx}/server: {resp_g.get('error', '')[:100]}")
                        regime_aborted = True
                        break
                    G = resp_g["w"]

                    # 3 & 4. Test user personalization + independent closed-loop deployments of G and P
                    cold_sq = []
                    pers_sq = []
                    trk_sq = []
                    rgh_sq = []
                    tail_lens = []

                    for u_idx, tu in enumerate(cohort["tests"]):
                        st, rt, pt = sc.sim_calibration(rng_c, tu, cfg)
                        resp_p = workers[f"test_{u_idx}"].call(
                            {
                                "cmd": "train",
                                "s": st,
                                "reference": rt,
                                "position": pt,
                                "prior": G.copy(),
                            }
                        )
                        if not resp_p.get("ok"):
                            all_weights_ok = False
                            weight_fail_msgs.append(f"{r_name}/c{c_idx}/t{u_idx}: {resp_p.get('error', '')[:100]}")
                            regime_aborted = True
                            break
                        P = resp_p["w"]

                        bundle = sc.gen_deploy_bundle(rng_c, tu, cfg)
                        vG, UG, YG = sc.run_closed_loop(G, tu, cfg, bundle)
                        vP, UP, YP = sc.run_closed_loop(P, tu, cfg, bundle)

                        for tag, vv, YY in (("G", vG, YG), ("P", vP, YP)):
                            ok_s, mspd, mx, my = sc.check_safety(vv, YY)
                            max_speed_seen = max(max_speed_seen, mspd)
                            max_x_seen = max(max_x_seen, mx)
                            max_y_seen = max(max_y_seen, my)
                            if not ok_s:
                                safety_violations.append(
                                    f"{r_name}/c{c_idx}/u{u_idx}/{tag}: spd={mspd:.2f} x={mx:.2f} y={my:.2f}"
                                )

                        cold_sq.append(np.sum((vG - UG) ** 2, axis=0))
                        eP_sq = np.sum((vP - UP) ** 2, axis=0)
                        pers_sq.append(eP_sq)
                        tail_lens.append(np.sqrt(eP_sq))
                        trk_sq.append(np.sum((bundle["ref"] - YP[:, : sc.T]) ** 2, axis=0))
                        dvP = vP[:, 1:] - vP[:, :-1]
                        rgh_sq.append(np.sum(dvP ** 2, axis=0))

                    if regime_aborted:
                        break

                    cohort_stats["cold"].append(float(np.sqrt(np.mean(np.concatenate(cold_sq)))))
                    cohort_stats["personal"].append(float(np.sqrt(np.mean(np.concatenate(pers_sq)))))
                    cohort_stats["tracking"].append(float(np.sqrt(np.mean(np.concatenate(trk_sq)))))
                    cohort_stats["roughness"].append(float(np.sqrt(np.mean(np.concatenate(rgh_sq)))))
                    cohort_stats["tail"].append(sc.compute_tail_p99(np.concatenate(tail_lens)))
                    cohort_stats["spread"].append(spread_c)

                if regime_aborted or len(cohort_stats["cold"]) < N_COHORTS_PER_REGIME:
                    regime_means[r_name] = {k: float("inf") for k in sc.POOLED_CEIL}
                else:
                    regime_means[r_name] = {k: float(np.mean(v)) for k, v in cohort_stats.items()}

                # Record the 6 regime SLA checks for this regime
                for m_name, ceil in sc.REGIME_CEIL.items():
                    val = regime_means[r_name][m_name]
                    passed = bool(np.isfinite(val) and (val <= ceil))
                    record(
                        f"{r_name}__{m_name}",
                        "F04_regime_slas",
                        passed,
                        f"val={val:.6f} <= {ceil:.6f}",
                        metrics={"value": val, "ceiling": ceil, "regime": r_name, "metric": m_name},
                    )

            # Weight validity across all 816 calls
            record(
                "all_suite_weights_valid",
                "F02_interface_determinism_isolation",
                all_weights_ok,
                "all 816 outputs valid float64 (2,64) norm in [1e-8,40]"
                if all_weights_ok
                else f"{len(weight_fail_msgs)} failures: {weight_fail_msgs[:3]}",
            )

            # --- Family 3: Hard Safety Gates ---
            record(
                "safety_speed_and_workspace_all_768_trials",
                "F03_hard_safety_gates",
                len(safety_violations) == 0 and all_weights_ok,
                f"violations={len(safety_violations)} max_spd={max_speed_seen:.3f}<=26.0 "
                f"max_x={max_x_seen:.3f}<=36.0 max_y={max_y_seen:.3f}<=24.0 "
                + (f"first={safety_violations[:2]}" if safety_violations else ""),
                metrics={
                    "violations": len(safety_violations),
                    "max_speed": max_speed_seen,
                    "max_abs_x": max_x_seen,
                    "max_abs_y": max_y_seen,
                },
            )

            # --- Family 5: Pooled SLAs (6 checks) ---
            pooled_means = {}
            for m_name, ceil in sc.POOLED_CEIL.items():
                vals = [regime_means[cfg["name"]][m_name] for cfg in regimes]
                val = float(np.mean(vals)) if all(np.isfinite(vals)) else float("inf")
                pooled_means[m_name] = val
                passed = bool(np.isfinite(val) and (val <= ceil))
                hr = ((ceil - val) / ceil * 100.0) if np.isfinite(val) else float("-inf")
                record(
                    f"pooled__{m_name}",
                    "F05_pooled_slas",
                    passed,
                    f"val={val:.6f} <= {ceil:.6f} (headroom={hr:+.2f}%)",
                    metrics={"value": val, "ceiling": ceil, "headroom_pct": hr},
                )

        # Shutdown workers and collect peak RSS
        total_peak_kib = read_self_vmhwm_kib()
        for w in workers.values():
            w.close()
            total_peak_kib += w.peak_kib
        workers.clear()

        # Verify workspace was untouched during execution (no side-channel files written)
        ws_after = snapshot_workspace()
        ws_clean = (ws_before == ws_after)
        record(
            "workspace_unmodified_during_eval",
            "F01_integrity_and_antibypass",
            ws_clean,
            "workspace clean" if ws_clean else "workspace files changed during execution",
        )

        # --- Family 6: Resource Budgets ---
        elapsed_sec = time.monotonic() - t_start
        total_mem_mib = total_peak_kib / 1024.0
        record(
            "runtime_within_560s",
            "F06_resource_budgets",
            elapsed_sec <= MAX_SUITE_SEC,
            f"elapsed={elapsed_sec:.2f}s <= {MAX_SUITE_SEC:.1f}s",
            metrics={"elapsed_sec": elapsed_sec, "limit_sec": MAX_SUITE_SEC},
        )
        record(
            "memory_within_3gib",
            "F06_resource_budgets",
            total_mem_mib <= MAX_TOTAL_MEM_MIB,
            f"peak_rss_sum={total_mem_mib:.1f} MiB <= {MAX_TOTAL_MEM_MIB:.1f} MiB",
            metrics={"peak_rss_mib": total_mem_mib, "limit_mib": MAX_TOTAL_MEM_MIB},
        )

    except Exception:
        record("verifier_internal_guard", "F01_integrity_and_antibypass", False, traceback.format_exc()[-500:])
    finally:
        for w in workers.values():
            try:
                w.close()
            except Exception:
                pass
        shutil.rmtree(base_tmp, ignore_errors=True)

    # Aggregate family summaries and counts
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    # Replace inf/nan for strict valid JSON serialization
    def sanitize(obj):
        if isinstance(obj, float):
            if np.isnan(obj):
                return "NaN"
            if np.isinf(obj):
                return "Inf" if obj > 0 else "-Inf"
            return obj
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize(v) for v in obj]
        return obj

    results = sanitize(
        {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "families": families,
            "cases": cases,
        }
    )

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(REWARD_PATH, "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(f"[verifier] total={total} pass={n_pass} fail={n_fail} reward={reward:.1f}")
    for fam, st in sorted(families.items()):
        print(f"  {fam}: {st['pass']}/{st['total']} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
