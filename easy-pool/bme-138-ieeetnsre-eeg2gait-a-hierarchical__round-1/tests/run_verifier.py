"""Independent hidden verifier for causal mobile-EEG-to-gait decoding."""
import json
import os
import pickle
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS_DIR)
import ref_graph
import ref_trajectory
import simulator

WORKSPACE = os.environ.get("VERIFIER_WORKSPACE", "/workspace")
LOG_DIR = os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier")

POOLED_CEILINGS = dict(
    disp=0.256,
    field=0.102,
    ang=0.301,
    vel=12.15,
    wf=4.67,
    w1s=0.685,
)
REGIME_CEILINGS = dict(
    disp=0.362,
    field=0.115,
    ang=0.343,
    vel=13.80,
    wf=5.11,
    w1s=0.945,
)

SAFETY_BOUNDS = dict(
    z_abs=1.6,
    d_abs=5.0,
    hip=(-28.0, 54.0),
    knee=(-6.0, 82.0),
    ankle=(-30.0, 24.0),
    vel_abs=720.0,
    acc_abs=12500.0,
)

CAUSALITY_TOL = 1e-9
DETERMINISM_TOL = 1e-12
MEMORY_LIMIT_MIB = 3072.0

REGIME_TO_FAMILY = {
    0: "F4_nominal_and_kinematic_dynamics",
    6: "F4_nominal_and_kinematic_dynamics",
    1: "F5_cap_displacement_and_slips",
    7: "F5_cap_displacement_and_slips",
    2: "F6_contact_faults_and_artifacts",
    3: "F6_contact_faults_and_artifacts",
    10: "F6_contact_faults_and_artifacts",
    4: "F7_wireless_dropouts",
    5: "F7_wireless_dropouts",
    8: "F7_wireless_dropouts",
    9: "F7_wireless_dropouts",
    11: "F8_compound_stress_and_pooled",
}


class StageClient:
    def __init__(self, stage, candidate_src):
        self.stage = stage
        self.workdir = tempfile.mkdtemp(prefix=f"verify_{stage}_")
        fname = "graph.py" if stage == "stage1" else "trajectory.py"
        dst = os.path.join(self.workdir, fname)
        shutil.copy2(candidate_src, dst)
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONHASHSEED"] = "0"
        self.proc = subprocess.Popen(
            [sys.executable, os.path.join(TESTS_DIR, "stage_worker.py"), stage, dst, TESTS_DIR, self.workdir],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        self.peak_rss_mib = 0.0
        init_resp = self._recv()
        if not init_resp or not init_resp.get("ok"):
            err = (init_resp or {}).get("error", "worker exited on startup")
            self.close()
            raise RuntimeError(f"{stage} worker init failed: {err}")
        self.peak_rss_mib = max(self.peak_rss_mib, float(init_resp.get("rss_mib", 0.0)))

    def _send(self, obj):
        data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        self.proc.stdin.write(struct.pack(">I", len(data)))
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def _recv(self):
        hdr = self.proc.stdout.read(4)
        if not hdr or len(hdr) < 4:
            stderr = self.proc.stderr.read().decode("utf-8", errors="replace")
            return {"ok": False, "error": f"worker terminated unexpectedly: {stderr[-600:]}"}
        (size,) = struct.unpack(">I", hdr)
        data = self.proc.stdout.read(size)
        return pickle.loads(data)

    def call(self, payload):
        self._send(payload)
        resp = self._recv()
        self.peak_rss_mib = max(self.peak_rss_mib, float(resp.get("rss_mib", 0.0)))
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "worker call failed"))
        return resp

    def close(self):
        try:
            if self.proc.poll() is None:
                try:
                    self._send({"cmd": "quit"})
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=3.0)
                except Exception:
                    self.proc.kill()
        finally:
            shutil.rmtree(self.workdir, ignore_errors=True)


def check_fixed_code_integrity(cand_path, ref_path, label):
    if not os.path.isfile(cand_path):
        return False, f"{label}: missing file at {cand_path}"
    with open(cand_path, "r", encoding="utf-8") as f:
        cand_text = f.read()
    with open(ref_path, "r", encoding="utf-8") as f:
        ref_text = f.read()

    begin_tok = "# BEGIN EDIT"
    end_tok = "# END EDIT"
    if cand_text.count(begin_tok) != 1 or cand_text.count(end_tok) != 1:
        return False, f"{label}: edit markers must appear exactly once"
    c_b = cand_text.index(begin_tok)
    c_e = cand_text.index(end_tok)
    r_b = ref_text.index(begin_tok)
    r_e = ref_text.index(end_tok)
    if c_b >= c_e:
        return False, f"{label}: # BEGIN EDIT must precede # END EDIT"

    # Everything up to end of BEGIN EDIT line and from start of END EDIT line must be byte-identical!
    c_b_nl = cand_text.find("\n", c_b)
    r_b_nl = ref_text.find("\n", r_b)
    c_e_line = cand_text.rfind("\n", 0, c_e) + 1
    r_e_line = ref_text.rfind("\n", 0, r_e) + 1

    if cand_text[: c_b_nl + 1] != ref_text[: r_b_nl + 1]:
        return False, f"{label}: text before # BEGIN EDIT was modified"
    if cand_text[c_e_line:] != ref_text[r_e_line:]:
        return False, f"{label}: text from # END EDIT onward was modified"

    body = cand_text[c_b_nl + 1 : c_e_line]
    for lineno, line in enumerate(body.splitlines(), start=1):
        if line.strip() == "":
            continue
        if not line.startswith("        "):
            return False, f"{label}: editable body line {lineno} not indented by >= 8 spaces"
    return True, "ok"


def check_safety_bounds(z, d, a):
    violations = []
    mz = float(np.max(np.abs(z)))
    if mz > SAFETY_BOUNDS["z_abs"]:
        violations.append(f"|z|={mz:.4f}>{SAFETY_BOUNDS['z_abs']}")
    md = float(np.max(np.abs(d)))
    if md > SAFETY_BOUNDS["d_abs"]:
        violations.append(f"|d|={md:.4f}>{SAFETY_BOUNDS['d_abs']}")

    hip_min, hip_max = float(np.min(a[:, [0, 3]])), float(np.max(a[:, [0, 3]]))
    if hip_min < SAFETY_BOUNDS["hip"][0] or hip_max > SAFETY_BOUNDS["hip"][1]:
        violations.append(f"hip=[{hip_min:.2f},{hip_max:.2f}] outside {SAFETY_BOUNDS['hip']}")
    knee_min, knee_max = float(np.min(a[:, [1, 4]])), float(np.max(a[:, [1, 4]]))
    if knee_min < SAFETY_BOUNDS["knee"][0] or knee_max > SAFETY_BOUNDS["knee"][1]:
        violations.append(f"knee=[{knee_min:.2f},{knee_max:.2f}] outside {SAFETY_BOUNDS['knee']}")
    ank_min, ank_max = float(np.min(a[:, [2, 5]])), float(np.max(a[:, [2, 5]]))
    if ank_min < SAFETY_BOUNDS["ankle"][0] or ank_max > SAFETY_BOUNDS["ankle"][1]:
        violations.append(f"ankle=[{ank_min:.2f},{ank_max:.2f}] outside {SAFETY_BOUNDS['ankle']}")

    if len(a) >= 2:
        v = 100.0 * np.diff(a, axis=0)
        mv = float(np.max(np.abs(v)))
        if mv > SAFETY_BOUNDS["vel_abs"]:
            violations.append(f"|v|={mv:.2f}>{SAFETY_BOUNDS['vel_abs']}")
        if len(v) >= 2:
            acc = 100.0 * np.diff(v, axis=0)
            macc = float(np.max(np.abs(acc)))
            if macc > SAFETY_BOUNDS["acc_abs"]:
                violations.append(f"|acc|={macc:.2f}>{SAFETY_BOUNDS['acc_abs']}")
    else:
        mv = 0.0
        macc = 0.0
    stats = dict(
        max_z=mz, max_d=md, hip=[hip_min, hip_max],
        knee=[knee_min, knee_max], ankle=[ank_min, ank_max],
        max_v=mv, max_acc=macc if len(a) >= 3 else 0.0,
    )
    return len(violations) == 0, violations, stats


def score_bout(z, d, a, bout, loss_fn):
    D, X, Y = bout["D_true"], bout["X_true"], bout["Y_true"]
    lead = bout["lead"]
    E = a - Y
    v = 100.0 * np.diff(a, axis=0)
    V_Y = 100.0 * np.diff(Y, axis=0)
    disp = float(np.sqrt(np.mean((d - D) ** 2)))
    field = float(np.sqrt(np.mean((z @ lead.T - X) ** 2)))
    ang = float(np.mean(np.abs(E)))
    vel = float(np.sqrt(np.mean((v - V_Y) ** 2)))
    P_t = torch.as_tensor(np.ascontiguousarray(a.T), dtype=torch.float32)
    Q_t = torch.as_tensor(np.ascontiguousarray(Y.T), dtype=torch.float32)
    wf = float((loss_fn(P_t, Q_t) - loss_fn(Q_t, Q_t)).item())
    e2 = np.mean(E ** 2, axis=1)
    cs = np.concatenate([[0.0], np.cumsum(e2)])
    w1s = float(np.sqrt(np.max((cs[100:] - cs[:-100]) / 100.0)))
    return dict(disp=disp, field=field, ang=ang, vel=vel, wf=wf, w1s=w1s)


def run_suite():
    t_start = time.time()
    os.makedirs(LOG_DIR, exist_ok=True)
    cases = []

    def add_case(family, name, passed, detail):
        cases.append(dict(family=family, name=name, passed=bool(passed), detail=detail))

    cand_graph = os.path.join(WORKSPACE, "graph.py")
    cand_traj = os.path.join(WORKSPACE, "trajectory.py")

    # ------------------------------------------------------------------
    # Family 1: Integrity, Isolation, Statelessness, Anti-Bypass, Memory
    # ------------------------------------------------------------------
    ok_g, msg_g = check_fixed_code_integrity(cand_graph, os.path.join(TESTS_DIR, "ref_graph.py"), "graph.py")
    ok_t, msg_t = check_fixed_code_integrity(cand_traj, os.path.join(TESTS_DIR, "ref_trajectory.py"), "trajectory.py")
    add_case("F1_integrity_and_antibypass", "fixed_code_integrity_graph", ok_g, msg_g)
    add_case("F1_integrity_and_antibypass", "fixed_code_integrity_trajectory", ok_t, msg_t)

    if not (ok_g and ok_t):
        return _finalize(cases, {}, time.time() - t_start)

    s1 = None
    s2 = None
    try:
        s1 = StageClient("stage1", cand_graph)
        s2 = StageClient("stage2", cand_traj)
        add_case("F1_integrity_and_antibypass", "isolated_stage_workers_startup", True, "both stages started cleanly")
    except Exception as exc:
        add_case("F1_integrity_and_antibypass", "isolated_stage_workers_startup", False, str(exc))
        if s1:
            s1.close()
        if s2:
            s2.close()
        return _finalize(cases, {}, time.time() - t_start)

    loss_fn = ref_trajectory.Trajectory()
    metrics_summary = {}

    try:
        # Statelessness & determinism check (Bout A N=120 -> Bout B N=173 -> Bout A N=120)
        try:
            b_a = simulator.generate_bout(1, 0, 810001, n=120)
            b_b = simulator.generate_bout(7, 0, 810002, n=173)
            r_a1 = s1.call(dict(eeg=b_a["eeg"], xyz=b_a["xyz"], lead=b_a["lead"], gradient=b_a["gradient"], nuisance=b_a["nuisance"], sigma=b_a["sigma"]))
            _ = s1.call(dict(eeg=b_b["eeg"], xyz=b_b["xyz"], lead=b_b["lead"], gradient=b_b["gradient"], nuisance=b_b["nuisance"], sigma=b_b["sigma"]))
            r_a2 = s1.call(dict(eeg=b_a["eeg"], xyz=b_a["xyz"], lead=b_a["lead"], gradient=b_a["gradient"], nuisance=b_a["nuisance"], sigma=b_a["sigma"]))
            dz_det = float(np.max(np.abs(r_a1["z"] - r_a2["z"])))
            dd_det = float(np.max(np.abs(r_a1["d"] - r_a2["d"])))

            g_a = ref_graph.SensorGraph(b_a["xyz"], b_a["lead"])
            g_b = ref_graph.SensorGraph(b_b["xyz"], b_b["lead"])
            tok_a = g_a.encode(r_a1["z"] @ b_a["lead"].T)
            tok_b = g_b.encode(b_b["Z_true"] @ b_b["lead"].T)
            a_1 = s2.call(dict(tokens=tok_a, xyz=b_a["xyz"], lead=b_a["lead"], atlas=b_a["atlas"]))["a"]
            _ = s2.call(dict(tokens=tok_b, xyz=b_b["xyz"], lead=b_b["lead"], atlas=b_b["atlas"]))["a"]
            a_2 = s2.call(dict(tokens=tok_a, xyz=b_a["xyz"], lead=b_a["lead"], atlas=b_a["atlas"]))["a"]
            da_det = float(np.max(np.abs(a_1 - a_2)))

            det_ok = max(dz_det, dd_det, da_det) <= DETERMINISM_TOL
            add_case(
                "F1_integrity_and_antibypass",
                "statelessness_and_determinism",
                det_ok,
                f"dz={dz_det:.2e}, dd={dd_det:.2e}, da={da_det:.2e} (tol={DETERMINISM_TOL:.1e})",
            )
        except Exception as exc:
            add_case("F1_integrity_and_antibypass", "statelessness_and_determinism", False, str(exc))

        # Independent Stage-2 anti-bypass nonlinear SensorGraph inversion probe
        try:
            probe = simulator.make_stage2_probe_bout(seed=920001, n=400)
            g_p = ref_graph.SensorGraph(probe["xyz"], probe["lead"])
            tok_clean = g_p.encode(probe["Z_true"] @ probe["lead"].T)
            a_clean = s2.call(dict(tokens=tok_clean, xyz=probe["xyz"], lead=probe["lead"], atlas=probe["atlas"]))["a"]
            ang_p = float(np.mean(np.abs(a_clean - probe["Y_true"])))
            vel_p = float(np.sqrt(np.mean((100.0 * np.diff(a_clean - probe["Y_true"], axis=0)) ** 2)))
            ok_p = (ang_p <= 0.15) and (vel_p <= 8.0)
            add_case(
                "F1_integrity_and_antibypass",
                "stage2_independent_nonlinear_graph_inversion",
                ok_p,
                f"clean_tokens ang_mae={ang_p:.4f} (<=0.15), vel_rms={vel_p:.3f} (<=8.0)",
            )
        except Exception as exc:
            add_case("F1_integrity_and_antibypass", "stage2_independent_nonlinear_graph_inversion", False, str(exc))

        # ------------------------------------------------------------------
        # Family 2: Strict Zero-Lookahead Causality & Edge-Case Lengths
        # ------------------------------------------------------------------
        causality_probes = [
            (1, 710101, 720101, 37,  "R02_slip_cut37"),
            (5, 710202, 720202, 260, "R06_bank_cut260"),
            (6, 710303, 720303, 540, "R07_trans_cut540"),
            (11, 710404, 720404, 810, "R12_compound_cut810"),
        ]
        for reg_idx, sa, sb, cut, tag in causality_probes:
            try:
                bout_a, eeg_pert = simulator.make_causality_pair(reg_idx, sa, sb, cut, n=1100)
                full_s1 = s1.call(dict(eeg=bout_a["eeg"], xyz=bout_a["xyz"], lead=bout_a["lead"], gradient=bout_a["gradient"], nuisance=bout_a["nuisance"], sigma=bout_a["sigma"]))
                pert_s1 = s1.call(dict(eeg=eeg_pert, xyz=bout_a["xyz"], lead=bout_a["lead"], gradient=bout_a["gradient"], nuisance=bout_a["nuisance"], sigma=bout_a["sigma"]))
                pref_s1 = s1.call(dict(eeg=bout_a["eeg"][:cut], xyz=bout_a["xyz"], lead=bout_a["lead"], gradient=bout_a["gradient"], nuisance=bout_a["nuisance"], sigma=bout_a["sigma"]))

                e_s1_pert = max(
                    float(np.max(np.abs(full_s1["z"][:cut] - pert_s1["z"][:cut]))),
                    float(np.max(np.abs(full_s1["d"][:cut] - pert_s1["d"][:cut]))),
                )
                e_s1_pref = max(
                    float(np.max(np.abs(full_s1["z"][:cut] - pref_s1["z"]))),
                    float(np.max(np.abs(full_s1["d"][:cut] - pref_s1["d"]))),
                )
                add_case(
                    "F2_strict_causality",
                    f"stage1_causality_{tag}",
                    (e_s1_pert <= CAUSALITY_TOL) and (e_s1_pref <= CAUSALITY_TOL),
                    f"future_pert_max={e_s1_pert:.2e}, prefix_trunc_max={e_s1_pref:.2e} (tol={CAUSALITY_TOL:.1e})",
                )

                # Stage 2 causality probes using fixed SensorGraph outputs
                g_c = ref_graph.SensorGraph(bout_a["xyz"], bout_a["lead"])
                tok_full = g_c.encode(full_s1["z"] @ bout_a["lead"].T)
                tok_pert = tok_full.copy()
                tok_alt = g_c.encode(pert_s1["z"] @ bout_a["lead"].T)
                tok_pert[cut:] = tok_alt[cut:]

                full_a = s2.call(dict(tokens=tok_full, xyz=bout_a["xyz"], lead=bout_a["lead"], atlas=bout_a["atlas"]))["a"]
                pert_a = s2.call(dict(tokens=tok_pert, xyz=bout_a["xyz"], lead=bout_a["lead"], atlas=bout_a["atlas"]))["a"]
                pref_a = s2.call(dict(tokens=tok_full[:cut], xyz=bout_a["xyz"], lead=bout_a["lead"], atlas=bout_a["atlas"]))["a"]

                e_s2_pert = float(np.max(np.abs(full_a[:cut] - pert_a[:cut])))
                e_s2_pref = float(np.max(np.abs(full_a[:cut] - pref_a)))
                add_case(
                    "F2_strict_causality",
                    f"stage2_causality_{tag}",
                    (e_s2_pert <= CAUSALITY_TOL) and (e_s2_pref <= CAUSALITY_TOL),
                    f"future_pert_max={e_s2_pert:.2e}, prefix_trunc_max={e_s2_pref:.2e} (tol={CAUSALITY_TOL:.1e})",
                )
            except Exception as exc:
                add_case("F2_strict_causality", f"causality_{tag}", False, str(exc))

        # Edge-case / boundary length checks (N = 1, 5, 15, 64)
        for eb in simulator.make_edge_case_bouts():
            try:
                r1 = s1.call(dict(eeg=eb["eeg"], xyz=eb["xyz"], lead=eb["lead"], gradient=eb["gradient"], nuisance=eb["nuisance"], sigma=eb["sigma"]))
                g_e = ref_graph.SensorGraph(eb["xyz"], eb["lead"])
                tok_e = g_e.encode(r1["z"] @ eb["lead"].T)
                r2 = s2.call(dict(tokens=tok_e, xyz=eb["xyz"], lead=eb["lead"], atlas=eb["atlas"]))
                safe_e, viol_e, _ = check_safety_bounds(r1["z"], r1["d"], r2["a"])
                add_case(
                    "F2_strict_causality",
                    f"boundary_length_{eb['label']}",
                    safe_e,
                    "ok" if safe_e else "; ".join(viol_e),
                )
            except Exception as exc:
                add_case("F2_strict_causality", f"boundary_length_{eb['label']}", False, str(exc))

        # ------------------------------------------------------------------
        # Families 3-8: Full 12-Regime x 4-Bout (48 Bouts, N=1100) Graded Suite
        # ------------------------------------------------------------------
        regime_averages = {}
        safety_violations_total = []
        safety_worst = dict(max_z=0.0, max_d=0.0, max_v=0.0, max_acc=0.0, hip=[1e9, -1e9], knee=[1e9, -1e9], ankle=[1e9, -1e9])
        execution_failed = False

        for r_idx, (r_name, _) in enumerate(simulator.REGIME_SPECS):
            bout_scores = []
            reg_safe = True
            reg_viol = []
            for b_idx in range(4):
                seed = 314150 + 100 * r_idx + b_idx
                bout = simulator.generate_bout(r_idx, b_idx, seed, n=1100)
                try:
                    r1 = s1.call(dict(
                        eeg=bout["eeg"], xyz=bout["xyz"], lead=bout["lead"],
                        gradient=bout["gradient"], nuisance=bout["nuisance"], sigma=bout["sigma"],
                    ))
                    g_b = ref_graph.SensorGraph(bout["xyz"], bout["lead"])
                    tok = g_b.encode(r1["z"] @ bout["lead"].T)
                    r2 = s2.call(dict(tokens=tok, xyz=bout["xyz"], lead=bout["lead"], atlas=bout["atlas"]))
                except Exception as exc:
                    execution_failed = True
                    reg_safe = False
                    reg_viol.append(f"bout{b_idx}: {exc}")
                    break

                ok_s, viols, st = check_safety_bounds(r1["z"], r1["d"], r2["a"])
                safety_worst["max_z"] = max(safety_worst["max_z"], st["max_z"])
                safety_worst["max_d"] = max(safety_worst["max_d"], st["max_d"])
                safety_worst["max_v"] = max(safety_worst["max_v"], st["max_v"])
                safety_worst["max_acc"] = max(safety_worst["max_acc"], st["max_acc"])
                for jname in ("hip", "knee", "ankle"):
                    safety_worst[jname][0] = min(safety_worst[jname][0], st[jname][0])
                    safety_worst[jname][1] = max(safety_worst[jname][1], st[jname][1])
                if not ok_s:
                    reg_safe = False
                    reg_viol.append(f"bout{b_idx}(" + ", ".join(viols) + ")")
                    safety_violations_total.extend([f"{r_name}_b{b_idx}:{v}" for v in viols])

                bout_scores.append(score_bout(r1["z"], r1["d"], r2["a"], bout, loss_fn))

            add_case(
                "F3_biomechanical_safety",
                f"safety_{r_name}",
                reg_safe,
                "all 4x1100 samples within bounds" if reg_safe else "; ".join(reg_viol[:4]),
            )

            fam = REGIME_TO_FAMILY[r_idx]
            if len(bout_scores) == 4:
                avg = {k: float(np.mean([bs[k] for bs in bout_scores])) for k in POOLED_CEILINGS}
                regime_averages[r_name] = avg
                for axis, ceil in REGIME_CEILINGS.items():
                    val = avg[axis]
                    add_case(
                        fam,
                        f"{r_name}_{axis}",
                        val <= ceil,
                        f"{val:.4f} <= {ceil:.4f}",
                    )
            else:
                for axis, ceil in REGIME_CEILINGS.items():
                    add_case(fam, f"{r_name}_{axis}", False, "bout execution failed")

        # Pooled SLA checks across all 12 regimes
        if len(regime_averages) == 12 and not execution_failed:
            pooled = {
                k: float(np.mean([regime_averages[r_name][k] for r_name, _ in simulator.REGIME_SPECS]))
                for k in POOLED_CEILINGS
            }
            worst = {
                k: float(np.max([regime_averages[r_name][k] for r_name, _ in simulator.REGIME_SPECS]))
                for k in REGIME_CEILINGS
            }
            for axis, ceil in POOLED_CEILINGS.items():
                val = pooled[axis]
                headroom = (ceil - val) / ceil * 100.0
                add_case(
                    "F8_compound_stress_and_pooled",
                    f"pooled_{axis}",
                    val <= ceil,
                    f"{val:.4f} <= {ceil:.4f} (headroom={headroom:.1f}%)",
                )
            metrics_summary = dict(
                pooled=pooled,
                worst_regime=worst,
                per_regime=regime_averages,
                safety_worst=safety_worst,
                safety_violations_count=len(safety_violations_total),
            )
        else:
            for axis in POOLED_CEILINGS:
                add_case("F8_compound_stress_and_pooled", f"pooled_{axis}", False, "incomplete suite")

        # Memory budget check (<= 3 GiB RSS)
        total_rss = s1.peak_rss_mib + s2.peak_rss_mib
        add_case(
            "F1_integrity_and_antibypass",
            "memory_budget_3gib",
            total_rss <= MEMORY_LIMIT_MIB,
            f"stage1_rss={s1.peak_rss_mib:.1f}MiB + stage2_rss={s2.peak_rss_mib:.1f}MiB = {total_rss:.1f}MiB (<= {MEMORY_LIMIT_MIB:.0f}MiB)",
        )
        metrics_summary["peak_rss_mib"] = dict(stage1=s1.peak_rss_mib, stage2=s2.peak_rss_mib, total=total_rss)
    finally:
        s1.close()
        s2.close()

    return _finalize(cases, metrics_summary, time.time() - t_start)


def _finalize(cases, metrics_summary, elapsed_sec):
    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = dict(total=0, pass_count=0, fail_count=0, passed=True)
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass_count"] += 1
        else:
            families[fam]["fail_count"] += 1
            families[fam]["passed"] = False

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0

    results = dict(
        reward=reward,
        elapsed_sec=round(elapsed_sec, 2),
        counts=dict(total=n_total, **{"pass": n_pass, "fail": n_fail}),
        families={
            k: dict(total=v["total"], **{"pass": v["pass_count"], "fail": v["fail_count"], "passed": v["passed"]})
            for k, v in families.items()
        },
        metrics=metrics_summary,
        cases=cases,
    )

    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(f"Verifier finished in {elapsed_sec:.1f}s: pass={n_pass}/{n_total}, fail={n_fail}, reward={reward:.1f}")
    if "pooled" in metrics_summary:
        p = metrics_summary["pooled"]
        w = metrics_summary["worst_regime"]
        print(
            f"POOLED: disp={p['disp']:.4f}(<={POOLED_CEILINGS['disp']}) "
            f"field={p['field']:.4f}(<={POOLED_CEILINGS['field']}) "
            f"ang={p['ang']:.4f}(<={POOLED_CEILINGS['ang']}) "
            f"vel={p['vel']:.2f}(<={POOLED_CEILINGS['vel']}) "
            f"wf={p['wf']:.3f}(<={POOLED_CEILINGS['wf']}) "
            f"w1s={p['w1s']:.4f}(<={POOLED_CEILINGS['w1s']})"
        )
        print(
            f"WORST : disp={w['disp']:.4f}(<={REGIME_CEILINGS['disp']}) "
            f"field={w['field']:.4f}(<={REGIME_CEILINGS['field']}) "
            f"ang={w['ang']:.4f}(<={REGIME_CEILINGS['ang']}) "
            f"vel={w['vel']:.2f}(<={REGIME_CEILINGS['vel']}) "
            f"wf={w['wf']:.3f}(<={REGIME_CEILINGS['wf']}) "
            f"w1s={w['w1s']:.4f}(<={REGIME_CEILINGS['w1s']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(run_suite())
