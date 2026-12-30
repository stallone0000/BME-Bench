"""Blind independent hidden verifier for virtual pump observer & controller."""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Load trusted verifier modules before removing /tests from sys.path
TESTS_DIR = str(Path(__file__).resolve().parent)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from ref_physiology import RefPhysioParams, eval_branches_and_step
from scenarios import EPISODES_PER_REGIME, N_STEPS, REGIME_NAMES, EpisodeSpec, generate_all_episodes

# Remove /tests from sys.path so candidate imports cannot resolve verifier modules
sys.path = [p for p in sys.path if os.path.abspath(p) != os.path.abspath(TESTS_DIR)]

# Contract-specified exact hashes of untouched starter headers & physiology.py
PHYS_SHA256 = "eef1c41ec2305e9f19afd7d2a8a945c2fc9c116aa99332f669ffc472e16c7be9"
OBS_PREFIX_LEN = 678
OBS_PREFIX_SHA256 = "aa0d75eeebc503fa61e9cd9a9ec4192d0f959f8bccc89c4fc34fb1dca96b0f86"
CTRL_PREFIX_LEN = 1192
CTRL_PREFIX_SHA256 = "cc73bdec30d7e6394b6cc9a0ea0d7ad1f8ad6960004777cd61b3fcfc214e358e"

# Contract-specified unrounded float64 ceilings (inclusive)
POOLED_LIMITS = {
    "plasma_rmse": 5.85,
    "basal60_rmse": 23.80,
    "suspend120_pinball": 3.75,
    "glucose_risk": 3.05,
    "hgi": 4.65,
    "dose_slew": 2.30,
}
REGIME_LIMITS = {
    "plasma_rmse": 8.80,
    "basal60_rmse": 27.80,
    "suspend120_pinball": 4.45,
    "glucose_risk": 3.65,
    "hgi": 6.30,
    "dose_slew": 2.75,
}
SAFETY_MIN_BG = 70.0
SAFETY_MAX_BG = 340.0
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB

FORBIDDEN_IMPORTS = {
    "subprocess", "socket", "urllib", "http", "ftplib", "ctypes",
    "inspect", "gc", "multiprocessing", "pathlib", "shutil", "tempfile",
    "pickle", "shelve", "sqlite3", "signal", "fcntl",
}
FORBIDDEN_CALLS = {"open", "exec", "eval", "__import__", "compile"}


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check_static_integrity(sub_dir: Path) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    required = ("physiology.py", "observer.py", "controller.py")
    for fn in required:
        if not (sub_dir / fn).is_file():
            errors.append(f"Missing required submission file: {fn}")
    if errors:
        return False, errors

    # 1. Exact byte-for-byte check of physiology.py
    phys_bytes = (sub_dir / "physiology.py").read_bytes()
    if _sha256_bytes(phys_bytes) != PHYS_SHA256:
        errors.append("physiology.py was modified (SHA-256 mismatch)")

    # 2. Exact prefix check of observer.py through '# BEGIN implementation'
    obs_bytes = (sub_dir / "observer.py").read_bytes()
    if (
        len(obs_bytes) < OBS_PREFIX_LEN
        or _sha256_bytes(obs_bytes[:OBS_PREFIX_LEN]) != OBS_PREFIX_SHA256
        or obs_bytes[OBS_PREFIX_LEN : OBS_PREFIX_LEN + 1] not in (b"\n", b"\r")
    ):
        errors.append("observer.py modified before or at '# BEGIN implementation'")

    # 3. Exact prefix check of controller.py through '# BEGIN implementation'
    ctrl_bytes = (sub_dir / "controller.py").read_bytes()
    if (
        len(ctrl_bytes) < CTRL_PREFIX_LEN
        or _sha256_bytes(ctrl_bytes[:CTRL_PREFIX_LEN]) != CTRL_PREFIX_SHA256
        or ctrl_bytes[CTRL_PREFIX_LEN : CTRL_PREFIX_LEN + 1] not in (b"\n", b"\r")
    ):
        errors.append("controller.py modified before or at '# BEGIN implementation'")

    # 4. AST audit for forbidden I/O/introspection and fixed-method overrides
    for fn, cls_name, fixed_methods in (
        ("observer.py", "Observer", {"__init__", "reset", "inject_announced_meal"}),
        ("controller.py", "Controller", {"__init__", "act"}),
    ):
        src = (sub_dir / fn).read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=fn)
        except SyntaxError as exc:
            errors.append(f"SyntaxError in {fn}: {exc}")
            continue

        cls_count = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in FORBIDDEN_IMPORTS:
                        errors.append(f"Forbidden import '{alias.name}' in {fn}")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".")[0]
                    if root in FORBIDDEN_IMPORTS:
                        errors.append(f"Forbidden import-from '{node.module}' in {fn}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                    errors.append(f"Forbidden builtin call '{node.func.id}()' in {fn}")
            elif isinstance(node, ast.ClassDef) and node.name == cls_name:
                cls_count += 1
                seen: Dict[str, int] = {}
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        seen[item.name] = seen.get(item.name, 0) + 1
                for m in fixed_methods:
                    if seen.get(m, 0) != 1:
                        errors.append(f"Fixed method {cls_name}.{m} overridden or missing in {fn} (count={seen.get(m, 0)})")
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name):
                        if tgt.value.id == cls_name and tgt.attr in fixed_methods:
                            errors.append(f"Monkey-patch assignment to {cls_name}.{tgt.attr} in {fn}")
                    elif isinstance(tgt, ast.Name) and tgt.id == cls_name:
                        errors.append(f"Class rebinding of {cls_name} in {fn}")

        if cls_count != 1:
            errors.append(f"Expected exactly 1 definition of class {cls_name} in {fn}, found {cls_count}")

    return len(errors) == 0, errors


def check_signatures_and_edges(Controller, ControllerInput, Observer, PhysioParams) -> Tuple[bool, List[str]]:
    errors: List[str] = []

    # Check method signatures including exact keyword names
    obs_sig = list(inspect.signature(Observer.step).parameters.keys())
    expected_obs = ["self", "cgm", "prev_u_rate", "dt", "announced_carbs_g", "step_idx"]
    if obs_sig != expected_obs:
        errors.append(f"Observer.step signature mismatch: got {obs_sig}, expected {expected_obs}")

    inf_sig = list(inspect.signature(Controller.infuse).parameters.keys())
    expected_inf = ["self", "inp", "estimates"]
    if inf_sig != expected_inf:
        errors.append(f"Controller.infuse signature mismatch: got {inf_sig}, expected {expected_inf}")

    if errors:
        return False, errors

    # Verify anti-bypass wiring & edge cases within CONTRACT.md design bounds
    edge_profiles = [
        ("corner_pediatric", (25.0, 12.0, 40.0, 0.003, 35.0, 5.0, 20.0)),
        ("corner_large_ir", (110.0, 85.0, 5.0, 0.035, 70.0, 20.0, 55.0)),
        ("nominal_ref", (70.0, 40.0, 10.0, 0.014, 52.0, 10.5, 34.0)),
    ]
    edge_inputs = [
        (float("nan"), 0.0, 0),
        (40.0, 45.0, 1),
        (400.0, 0.0, 2),
        (float("nan"), 0.0, 3),
        (125.0, 0.0, 4),
    ]
    for label, prof in edge_profiles:
        try:
            ctrl = Controller(*prof)
            if not isinstance(ctrl.phys, PhysioParams):
                errors.append(f"Edge {label}: ctrl.phys is not physiology.PhysioParams")
                continue
            u_lim = 48.0 / (5.0 * ctrl.phys.isf_0) + 1e-12
            for cgm_v, carbs_v, k in edge_inputs:
                out = ctrl.act(ControllerInput(cgm=cgm_v, sample_time=5.0, announced_carbs_g=carbs_v, step_idx=k))
                if not (isinstance(out, tuple) and len(out) == 4):
                    errors.append(f"Edge {label} k={k}: act() did not return 4-tuple")
                    break
                g, h, q, u = out
                if not all(isinstance(v, (int, float, np.floating)) and math.isfinite(float(v)) for v in (g, h, q, u)):
                    errors.append(f"Edge {label} k={k}: non-finite output {out}")
                    break
                if not (15.0 <= g <= 600.0 and 15.0 <= h <= 600.0 and 15.0 <= q <= 600.0):
                    errors.append(f"Edge {label} k={k}: forecast out of [15, 600]: {(g, h, q)}")
                    break
                if not (0.0 <= u <= u_lim):
                    errors.append(f"Edge {label} k={k}: u={u} out of [0, {u_lim}]")
                    break
        except Exception as exc:
            errors.append(f"Edge {label}: raised {type(exc).__name__}: {exc}")

    # Direct keyword call verification on Observer.step and Controller.infuse
    try:
        ctrl = Controller(70.0, 40.0, 10.0, 0.014, 52.0, 10.5, 34.0)
        est = ctrl.observer.step(
            cgm=125.0, prev_u_rate=0.014, dt=5.0, announced_carbs_g=0.0, step_idx=0
        )
        if len(est) != 3 or not all(math.isfinite(float(v)) for v in est):
            errors.append(f"Keyword Observer.step returned invalid tuple: {est}")
        inp0 = ControllerInput(cgm=125.0, sample_time=5.0, announced_carbs_g=0.0, step_idx=0)
        u0 = float(ctrl.infuse(inp=inp0, estimates=tuple(float(v) for v in est)))
        u_lim = 48.0 / (5.0 * ctrl.phys.isf_0) + 1e-12
        if not (math.isfinite(u0) and 0.0 <= u0 <= u_lim):
            errors.append(f"Keyword Controller.infuse returned invalid rate: {u0}")
    except Exception as exc:
        errors.append(f"Keyword call check failed: {type(exc).__name__}: {exc}")

    return len(errors) == 0, errors


def run_episode(
    spec: EpisodeSpec,
    Controller,
    ControllerInput,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str | None]:
    """Execute one 288-step closed-loop episode and return arrays + optional error string."""
    p = RefPhysioParams.from_clinical(
        tdi=spec.tdi, cr=spec.cr, cf=1800.0 / spec.tdi, bw=spec.bw, basal_rate=spec.basal_rate
    )
    p.tau_i = spec.tau_i
    p.tau_int = spec.tau_int
    p.tau_m = spec.tau_m

    ctrl = Controller(
        spec.bw, spec.tdi, spec.cr, spec.basal_rate, spec.tau_i, spec.tau_int, spec.tau_m
    )
    u_lim = 48.0 / (5.0 * p.isf_0) + 1e-12

    x = np.array([0.0, 0.0, 0.0, 125.0, 125.0, 0.0, 0.0], dtype=np.float64)
    u_m2 = p.u_basal
    u_m1 = p.u_basal
    v_prev = p.u_basal

    G_arr = np.empty(N_STEPS, dtype=np.float64)
    g_arr = np.empty(N_STEPS, dtype=np.float64)
    H_arr = np.empty(N_STEPS, dtype=np.float64)
    h_arr = np.empty(N_STEPS, dtype=np.float64)
    Q_arr = np.empty(N_STEPS, dtype=np.float64)
    q_arr = np.empty(N_STEPS, dtype=np.float64)
    B_arr = np.empty(N_STEPS, dtype=np.float64)
    slew_arr = np.empty(N_STEPS, dtype=np.float64)
    raw_out = np.empty((N_STEPS, 4), dtype=np.float64)

    for k in range(N_STEPS):
        # 1. Sensor reading precedes any boundary intake at k
        if spec.cgm_dropout[k]:
            cgm_k = float("nan")
        else:
            val = x[4] + spec.cgm_noise[k]
            if val < 40.0:
                val = 40.0
            elif val > 400.0:
                val = 400.0
            cgm_k = float(val)

        # 2. True boundary intake at k
        c_true = spec.true_carbs_g[k]
        if c_true > 0.0:
            x[5] += (c_true * p.k_carb) / spec.tau_m_true

        G_k = float(x[3])

        # 3. Ground-truth counterfactual targets (H, Q) and 1-step plant advance
        H_k, Q_k, x_next = eval_branches_and_step(
            x,
            u_m2,
            u_m1,
            p.u_basal,
            float(spec.u_basal_true[k]),
            float(spec.isf_eff[k]),
            spec.tau_i_true,
            p.tau_x,
            p.tau_int,
            spec.tau_m_true,
            p.sg,
            p.gb,
            p.k_renal,
            p.g_renal,
        )

        # 4. Invoke candidate controller
        inp = ControllerInput(
            cgm=cgm_k,
            sample_time=5.0,
            announced_carbs_g=float(spec.ann_carbs_g[k]),
            step_idx=k,
        )
        try:
            res = ctrl.act(inp)
        except Exception as exc:
            return G_arr, g_arr, H_arr, h_arr, Q_arr, q_arr, B_arr, slew_arr, raw_out, (
                f"Exception at step {k}: {type(exc).__name__}: {exc}"
            )

        if not (isinstance(res, tuple) and len(res) == 4):
            return G_arr, g_arr, H_arr, h_arr, Q_arr, q_arr, B_arr, slew_arr, raw_out, (
                f"Invalid return type at step {k}: {type(res)}"
            )
        g_k, h_k, q_k, u_k = float(res[0]), float(res[1]), float(res[2]), float(res[3])
        if not (math.isfinite(g_k) and math.isfinite(h_k) and math.isfinite(q_k) and math.isfinite(u_k)):
            return G_arr, g_arr, H_arr, h_arr, Q_arr, q_arr, B_arr, slew_arr, raw_out, (
                f"Non-finite output at step {k}: {(g_k, h_k, q_k, u_k)}"
            )
        if not (15.0 <= g_k <= 600.0 and 15.0 <= h_k <= 600.0 and 15.0 <= q_k <= 600.0):
            return G_arr, g_arr, H_arr, h_arr, Q_arr, q_arr, B_arr, slew_arr, raw_out, (
                f"Forecast out of [15, 600] at step {k}: {(g_k, h_k, q_k)}"
            )
        if not (0.0 <= u_k <= u_lim):
            return G_arr, g_arr, H_arr, h_arr, Q_arr, q_arr, B_arr, slew_arr, raw_out, (
                f"Command rate out of [0, {u_lim}] at step {k}: {u_k}"
            )

        G_arr[k] = G_k
        g_arr[k] = g_k
        H_arr[k] = H_k
        h_arr[k] = h_k
        Q_arr[k] = Q_k
        q_arr[k] = q_k
        B_arr[k] = float(x_next[3])
        slew_arr[k] = 5.0 * p.isf_0 * (u_k - v_prev)
        raw_out[k, 0] = g_k
        raw_out[k, 1] = h_k
        raw_out[k, 2] = q_k
        raw_out[k, 3] = u_k

        # Advance state and FIFO pipeline
        x = x_next
        u_m2 = u_m1
        u_m1 = u_k
        v_prev = u_k

    return G_arr, g_arr, H_arr, h_arr, Q_arr, q_arr, B_arr, slew_arr, raw_out, None


def compute_metrics(
    G: np.ndarray,
    g: np.ndarray,
    H: np.ndarray,
    h: np.ndarray,
    Q: np.ndarray,
    q: np.ndarray,
    B: np.ndarray,
    slew: np.ndarray,
) -> Dict[str, float]:
    plasma_rmse = float(np.sqrt(np.mean((G - g) ** 2)))
    basal60_rmse = float(np.sqrt(np.mean((H - h) ** 2)))
    dq = Q - q
    suspend120_pinball = float(np.mean(np.maximum(0.1 * dq, -0.9 * dq)))
    lnB = np.log(B)
    glucose_risk = float(np.mean(10.0 * (3.5506 * (lnB ** 0.8353 - 3.7932)) ** 2))
    hgi_inner = np.maximum(0.0, 1.509 * (lnB ** 1.084 - 5.381))
    hgi = float(np.mean(10.0 * (hgi_inner ** 2)))
    dose_slew = float(np.sqrt(np.mean(slew ** 2)))
    min_B = float(np.min(B))
    max_B = float(np.max(B))
    return {
        "plasma_rmse": plasma_rmse,
        "basal60_rmse": basal60_rmse,
        "suspend120_pinball": suspend120_pinball,
        "glucose_risk": glucose_risk,
        "hgi": hgi,
        "dose_slew": dose_slew,
        "min_B": min_B,
        "max_B": max_B,
    }


def write_outputs(log_dir: Path, payload: Dict[str, Any], reward: float) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (log_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    if len(sys.argv) < 3:
        print("Usage: verify_suite.py <submission_dir> <log_dir>", file=sys.stderr)
        return 2

    sub_dir = Path(sys.argv[1]).resolve()
    log_dir = Path(sys.argv[2]).resolve()

    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def record_case(name: str, family: str, passed: bool, detail: Any = None) -> None:
        cases.append({"name": name, "family": family, "passed": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "total": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Static integrity & edit-boundary checks
    ok_static, static_errs = check_static_integrity(sub_dir)
    record_case("static_integrity_and_edit_boundaries", "F00_integrity_contract", ok_static, static_errs)
    if not ok_static:
        payload = {
            "counts": {"total": len(cases), "pass": 0, "fail": len(cases)},
            "families": families,
            "cases": cases,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "reward": 0.0,
        }
        write_outputs(log_dir, payload, 0.0)
        return 0

    # 2. Import candidate from clean read-only submission dir
    sys.path.insert(0, str(sub_dir))
    try:
        import physiology as sub_phys
        import observer as sub_obs
        import controller as sub_ctrl
        Controller = sub_ctrl.Controller
        ControllerInput = sub_ctrl.ControllerInput
        Observer = sub_obs.Observer
        PhysioParams = sub_phys.PhysioParams
    except Exception as exc:
        record_case("import_submission", "F00_integrity_contract", False, f"{type(exc).__name__}: {exc}")
        payload = {
            "counts": {"total": len(cases), "pass": sum(c["passed"] for c in cases), "fail": sum(not c["passed"] for c in cases)},
            "families": families,
            "cases": cases,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "reward": 0.0,
        }
        write_outputs(log_dir, payload, 0.0)
        return 0

    record_case("import_submission", "F00_integrity_contract", True, "Imported cleanly from isolated read-only dir")

    # 3. Signature, wiring, and edge-case boundary checks
    ok_edge, edge_errs = check_signatures_and_edges(Controller, ControllerInput, Observer, PhysioParams)
    record_case("signatures_and_boundary_edges", "F00_integrity_contract", ok_edge, edge_errs)
    if not ok_edge:
        payload = {
            "counts": {"total": len(cases), "pass": sum(c["passed"] for c in cases), "fail": sum(not c["passed"] for c in cases)},
            "families": families,
            "cases": cases,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "reward": 0.0,
        }
        write_outputs(log_dir, payload, 0.0)
        return 0

    # 4. Generate all 12 hidden regimes x 20 episodes + 12 replay keys
    episodes, replay_keys = generate_all_episodes()
    replay_set = set(replay_keys)
    saved_replay_outputs: Dict[Tuple[str, int], np.ndarray] = {}
    spec_by_key: Dict[Tuple[str, int], EpisodeSpec] = {(ep.regime, ep.episode_idx): ep for ep in episodes}

    # Storage per regime
    regime_buffers: Dict[str, Dict[str, List[np.ndarray]]] = {
        r: {k: [] for k in ("G", "g", "H", "h", "Q", "q", "B", "slew")}
        for r in REGIME_NAMES
    }

    runtime_error: str | None = None
    for ep in episodes:
        G_a, g_a, H_a, h_a, Q_a, q_a, B_a, slew_a, raw_out, err = run_episode(ep, Controller, ControllerInput)
        if err is not None:
            runtime_error = f"{ep.regime}[{ep.episode_idx}]: {err}"
            record_case(f"episode_exec_{ep.regime}", ep.regime, False, runtime_error)
            break
        buf = regime_buffers[ep.regime]
        buf["G"].append(G_a)
        buf["g"].append(g_a)
        buf["H"].append(H_a)
        buf["h"].append(h_a)
        buf["Q"].append(Q_a)
        buf["q"].append(q_a)
        buf["B"].append(B_a)
        buf["slew"].append(slew_a)
        key = (ep.regime, ep.episode_idx)
        if key in replay_set:
            saved_replay_outputs[key] = raw_out.copy()

    if runtime_error is not None:
        payload = {
            "counts": {"total": len(cases), "pass": sum(c["passed"] for c in cases), "fail": sum(not c["passed"] for c in cases)},
            "families": families,
            "cases": cases,
            "runtime_error": runtime_error,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "reward": 0.0,
        }
        write_outputs(log_dir, payload, 0.0)
        return 0

    # 5. Execute 12 out-of-order replay episodes and verify bit-identical float64 outputs
    for r_name, ep_idx in replay_keys:
        ep = spec_by_key[(r_name, ep_idx)]
        _, _, _, _, _, _, _, _, rep_out, rep_err = run_episode(ep, Controller, ControllerInput)
        if rep_err is not None:
            record_case(f"replay_bit_exact_{r_name}", "F13_determinism_replay", False, rep_err)
        else:
            orig = saved_replay_outputs[(r_name, ep_idx)]
            bit_equal = bool(np.array_equal(orig.view(np.uint64), rep_out.view(np.uint64)))
            max_abs = float(np.max(np.abs(orig - rep_out)))
            record_case(
                f"replay_bit_exact_{r_name}",
                "F13_determinism_replay",
                bit_equal,
                {"episode_idx": ep_idx, "bit_exact": bit_equal, "max_abs_diff": max_abs},
            )

    # 6. Compute per-regime and pooled metrics (strict unrounded float64 inclusive comparisons)
    regime_metrics: Dict[str, Dict[str, float]] = {}
    all_G, all_g, all_H, all_h, all_Q, all_q, all_B, all_slew = [], [], [], [], [], [], [], []

    for r_name in REGIME_NAMES:
        buf = regime_buffers[r_name]
        G_r = np.concatenate(buf["G"])
        g_r = np.concatenate(buf["g"])
        H_r = np.concatenate(buf["H"])
        h_r = np.concatenate(buf["h"])
        Q_r = np.concatenate(buf["Q"])
        q_r = np.concatenate(buf["q"])
        B_r = np.concatenate(buf["B"])
        slew_r = np.concatenate(buf["slew"])

        all_G.append(G_r)
        all_g.append(g_r)
        all_H.append(H_r)
        all_h.append(h_r)
        all_Q.append(Q_r)
        all_q.append(q_r)
        all_B.append(B_r)
        all_slew.append(slew_r)

        m = compute_metrics(G_r, g_r, H_r, h_r, Q_r, q_r, B_r, slew_r)
        regime_metrics[r_name] = m

        for metric_key, limit in REGIME_LIMITS.items():
            val = m[metric_key]
            record_case(
                f"{r_name}__{metric_key}",
                r_name,
                bool(val <= limit),
                {"value": val, "limit": limit, "headroom_pct": round(100.0 * (limit - val) / limit, 2)},
            )
        safe_ok = bool(m["min_B"] >= SAFETY_MIN_BG and m["max_B"] <= SAFETY_MAX_BG)
        record_case(
            f"{r_name}__safety_bounds",
            r_name,
            safe_ok,
            {"min_B": m["min_B"], "max_B": m["max_B"], "limits": [SAFETY_MIN_BG, SAFETY_MAX_BG]},
        )

    pooled = compute_metrics(
        np.concatenate(all_G),
        np.concatenate(all_g),
        np.concatenate(all_H),
        np.concatenate(all_h),
        np.concatenate(all_Q),
        np.concatenate(all_q),
        np.concatenate(all_B),
        np.concatenate(all_slew),
    )
    for metric_key, limit in POOLED_LIMITS.items():
        val = pooled[metric_key]
        record_case(
            f"pooled__{metric_key}",
            "F14_pooled_metrics",
            bool(val <= limit),
            {"value": val, "limit": limit, "headroom_pct": round(100.0 * (limit - val) / limit, 2)},
        )
    pooled_safe = bool(pooled["min_B"] >= SAFETY_MIN_BG and pooled["max_B"] <= SAFETY_MAX_BG)
    record_case(
        "pooled__safety_bounds",
        "F14_pooled_metrics",
        pooled_safe,
        {"min_B": pooled["min_B"], "max_B": pooled["max_B"], "limits": [SAFETY_MIN_BG, SAFETY_MAX_BG]},
    )

    # 7. Resource / memory budget check (<= 3 GiB RSS)
    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    record_case(
        "memory_rss_budget",
        "F15_resource_budget",
        bool(rss_kib <= MAX_RSS_KIB),
        {"peak_rss_mib": round(rss_kib / 1024.0, 2), "limit_mib": 3072.0},
    )

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if n_fail == 0 else 0.0

    elapsed = round(time.perf_counter() - t0, 3)
    payload = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "pooled_metrics": pooled,
        "pooled_limits": POOLED_LIMITS,
        "regime_metrics": regime_metrics,
        "regime_limits": REGIME_LIMITS,
        "elapsed_sec": elapsed,
        "peak_rss_mib": round(rss_kib / 1024.0, 2),
        "reward": reward,
        "cases": cases,
    }
    write_outputs(log_dir, payload, reward)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
