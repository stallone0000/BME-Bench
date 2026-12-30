"""Independent adversarial verifier for causal mobile EEG-to-gait replay."""

from __future__ import annotations

import json
import os
import pickle
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(os.environ.get("VERIFIER_WORKSPACE", "/workspace"))
LOG_DIR = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))

sys.path.insert(0, str(TESTS_DIR))
import hidden_sim as hs
import ref_graph
import ref_trajectory

# Exact grading ceilings from CONTRACT.md
AXES = ("displacement", "motor_field", "angle", "velocity", "waveform", "worst_1s_angle")

POOLED_CEILINGS = {
    "displacement": 0.435,
    "motor_field": 0.148,
    "angle": 0.492,
    "velocity": 15.40,
    "waveform": 6.12,
    "worst_1s_angle": 1.14,
}

TIER_CEILINGS = {
    "single": {
        "displacement": 0.465,
        "motor_field": 0.160,
        "angle": 0.518,
        "velocity": 16.60,
        "waveform": 6.42,
        "worst_1s_angle": 1.38,
    },
    "paired": {
        "displacement": 0.518,
        "motor_field": 0.186,
        "angle": 0.600,
        "velocity": 19.00,
        "waveform": 7.25,
        "worst_1s_angle": 1.64,
    },
    "full": {
        "displacement": 0.655,
        "motor_field": 0.232,
        "angle": 0.692,
        "velocity": 20.60,
        "waveform": 8.30,
        "worst_1s_angle": 2.35,
    },
}

# Exact hard 3rd-order biomechanical and simulator safety bounds from CONTRACT.md
SAFETY_BOUNDS = {
    "z_max": 1.6,
    "d_max": 5.0,
    "hip_min": -22.0,
    "hip_max": 48.0,
    "knee_min": 0.0,
    "knee_max": 76.0,
    "ankle_min": -24.0,
    "ankle_max": 22.0,
    "vel_max": 620.0,
    "acc_max": 9800.0,
    "jerk_max": 240000.0,
}

CAUSALITY_TOL = 1e-9
MAX_MEMORY_MB = 3072.0  # 3 GiB total memory budget


class StageProcess:
    """Manages an isolated persistent worker subprocess for Stage 1 or Stage 2."""

    def __init__(self, stage: str, workdir: Path):
        self.stage = stage
        self.workdir = workdir
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, str(TESTS_DIR / "worker.py"), stage, str(workdir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        self.peak_rss_mb = 0.0
        resp = self._recv()
        if not resp or not resp.get("ok"):
            err = resp.get("error", "Unknown worker startup error") if resp else self._read_stderr()
            raise RuntimeError(f"{stage} worker startup failed: {err}")
        self.peak_rss_mb = max(self.peak_rss_mb, float(resp.get("peak_rss_mb", 0.0)))

    def _read_stderr(self) -> str:
        try:
            return self.proc.stderr.read().decode("utf-8", errors="replace")
        except Exception:
            return ""

    def _send(self, obj) -> None:
        payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        self.proc.stdin.write(struct.pack(">I", len(payload)))
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()

    def _recv(self):
        hdr = self.proc.stdout.read(4)
        if len(hdr) < 4:
            return None
        (length,) = struct.unpack(">I", hdr)
        buf = bytearray()
        while len(buf) < length:
            chunk = self.proc.stdout.read(length - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return pickle.loads(bytes(buf))

    def call(self, payload: dict) -> dict:
        self._send(payload)
        resp = self._recv()
        if resp is None:
            raise RuntimeError(f"{self.stage} worker crashed unexpectedly. stderr:\n{self._read_stderr()}")
        self.peak_rss_mb = max(self.peak_rss_mb, float(resp.get("peak_rss_mb", 0.0)))
        if not resp.get("ok"):
            raise RuntimeError(f"{self.stage} execution error:\n{resp.get('error', 'unknown')}")
        return resp

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self._send({"cmd": "quit"})
                self.proc.stdin.close()
                self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=3)
            except Exception:
                pass


def check_edit_region(cand_path: Path, ref_path: Path) -> tuple[bool, str]:
    """Verify exact preservation of markers and all text outside # BEGIN EDIT .. # END EDIT, plus >=8-space indent."""
    if not cand_path.is_file():
        return False, f"Missing submission file: {cand_path}"
    cand_text = cand_path.read_text(encoding="utf-8")
    ref_text = ref_path.read_text(encoding="utf-8")

    b_tag = "# BEGIN EDIT"
    e_tag = "# END EDIT"
    if cand_text.count(b_tag) != 1 or cand_text.count(e_tag) != 1:
        return False, f"{cand_path.name}: must contain exactly one '{b_tag}' and one '{e_tag}'"

    def split_parts(text: str):
        lines = text.splitlines(keepends=False)
        b_idx = next(i for i, ln in enumerate(lines) if b_tag in ln)
        e_idx = next(i for i, ln in enumerate(lines) if e_tag in ln)
        if e_idx <= b_idx:
            raise ValueError("END EDIT precedes BEGIN EDIT")
        return lines[: b_idx + 1], lines[b_idx + 1 : e_idx], lines[e_idx:]

    try:
        c_pre, c_mid, c_post = split_parts(cand_text)
        r_pre, _, r_post = split_parts(ref_text)
    except Exception as exc:
        return False, f"{cand_path.name}: malformed edit markers ({exc})"

    if c_pre != r_pre:
        return False, f"{cand_path.name}: modified code before/at # BEGIN EDIT"
    if c_post != r_post:
        return False, f"{cand_path.name}: modified code at/after # END EDIT"

    for offset, ln in enumerate(c_mid, start=1):
        if ln.strip() == "":
            continue
        if not ln.startswith("        "):
            return False, f"{cand_path.name}: nonblank line {offset} inside edit block has <8 leading spaces"

    return True, "ok"


def check_safety_bounds(z: np.ndarray, d: np.ndarray, a: np.ndarray) -> tuple[bool, dict]:
    """Check all 8 hard biomechanical and simulator safety bounds on every single sample."""
    z_max = float(np.max(np.abs(z)))
    d_max = float(np.max(np.abs(d)))
    hip_min = float(np.min(a[:, [0, 3]]))
    hip_max = float(np.max(a[:, [0, 3]]))
    knee_min = float(np.min(a[:, [1, 4]]))
    knee_max = float(np.max(a[:, [1, 4]]))
    ankle_min = float(np.min(a[:, [2, 5]]))
    ankle_max = float(np.max(a[:, [2, 5]]))

    v = 100.0 * np.diff(a, axis=0) if len(a) >= 2 else np.zeros((0, 6))
    acc = 100.0 * np.diff(v, axis=0) if len(v) >= 2 else np.zeros((0, 6))
    jerk = 100.0 * np.diff(acc, axis=0) if len(acc) >= 2 else np.zeros((0, 6))

    vel_max = float(np.max(np.abs(v))) if len(v) else 0.0
    acc_max = float(np.max(np.abs(acc))) if len(acc) else 0.0
    jerk_max = float(np.max(np.abs(jerk))) if len(jerk) else 0.0

    stats = {
        "z_max": z_max,
        "d_max": d_max,
        "hip_min": hip_min,
        "hip_max": hip_max,
        "knee_min": knee_min,
        "knee_max": knee_max,
        "ankle_min": ankle_min,
        "ankle_max": ankle_max,
        "vel_max": vel_max,
        "acc_max": acc_max,
        "jerk_max": jerk_max,
    }

    violations = []
    if z_max > SAFETY_BOUNDS["z_max"]:
        violations.append(f"z_max={z_max:.6f}>{SAFETY_BOUNDS['z_max']}")
    if d_max > SAFETY_BOUNDS["d_max"]:
        violations.append(f"d_max={d_max:.6f}>{SAFETY_BOUNDS['d_max']}")
    if hip_min < SAFETY_BOUNDS["hip_min"] or hip_max > SAFETY_BOUNDS["hip_max"]:
        violations.append(f"hip=[{hip_min:.4f},{hip_max:.4f}] outside [{SAFETY_BOUNDS['hip_min']},{SAFETY_BOUNDS['hip_max']}]")
    if knee_min < SAFETY_BOUNDS["knee_min"] or knee_max > SAFETY_BOUNDS["knee_max"]:
        violations.append(f"knee=[{knee_min:.4f},{knee_max:.4f}] outside [{SAFETY_BOUNDS['knee_min']},{SAFETY_BOUNDS['knee_max']}]")
    if ankle_min < SAFETY_BOUNDS["ankle_min"] or ankle_max > SAFETY_BOUNDS["ankle_max"]:
        violations.append(f"ankle=[{ankle_min:.4f},{ankle_max:.4f}] outside [{SAFETY_BOUNDS['ankle_min']},{SAFETY_BOUNDS['ankle_max']}]")
    if vel_max > SAFETY_BOUNDS["vel_max"]:
        violations.append(f"vel_max={vel_max:.4f}>{SAFETY_BOUNDS['vel_max']}")
    if acc_max > SAFETY_BOUNDS["acc_max"]:
        violations.append(f"acc_max={acc_max:.4f}>{SAFETY_BOUNDS['acc_max']}")
    if jerk_max > SAFETY_BOUNDS["jerk_max"]:
        violations.append(f"jerk_max={jerk_max:.4f}>{SAFETY_BOUNDS['jerk_max']}")

    stats["violations"] = violations
    return len(violations) == 0, stats


def score_bout(
    z: np.ndarray,
    d: np.ndarray,
    a: np.ndarray,
    bout: dict,
    loss_fn: ref_trajectory.Trajectory,
) -> dict[str, float]:
    """Compute all six contract error axes for a single bout."""
    d_err = float(np.sqrt(np.mean((d - bout["d_true"]) ** 2)))
    field_est = z @ bout["lead"].T
    field_err = float(np.sqrt(np.mean((field_est - bout["x_clean"]) ** 2)))

    e = a - bout["y_true"]
    angle_err = float(np.mean(np.abs(e)))

    v_est = 100.0 * np.diff(a, axis=0)
    v_true = 100.0 * np.diff(bout["y_true"], axis=0)
    vel_err = float(np.sqrt(np.mean((v_est - v_true) ** 2)))

    with torch.no_grad():
        pred_t = torch.as_tensor(np.ascontiguousarray(a.T), dtype=torch.float32)
        targ_t = torch.as_tensor(np.ascontiguousarray(bout["y_true"].T), dtype=torch.float32)
        wf_err = float((loss_fn(pred_t, targ_t) - loss_fn(targ_t, targ_t)).item())

    # Worst 1.0 s (100-sample) window RMS over all 6 joints: max_{0 <= k <= N-100} RMS(E[k:k+100])
    sq_row_mean = np.mean(e * e, axis=1)  # (N,)
    cs = np.concatenate([[0.0], np.cumsum(sq_row_mean)])
    win_mse = (cs[100:] - cs[:-100]) / 100.0
    worst_1s = float(np.sqrt(np.max(np.maximum(win_mse, 0.0))))

    return {
        "displacement": d_err,
        "motor_field": field_err,
        "angle": angle_err,
        "velocity": vel_err,
        "waveform": wf_err,
        "worst_1s_angle": worst_1s,
    }


def write_results(results: dict, reward: float) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")


def main() -> int:
    t_start = time.monotonic()
    cases: list[dict] = []
    families: dict[str, dict] = {}
    metrics_out: dict = {}

    def record_case(family: str, case_id: str, passed: bool, detail: str = "", extra: dict | None = None):
        entry = {"family": family, "id": case_id, "pass": bool(passed), "detail": detail}
        if extra:
            entry["metrics"] = extra
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    tmp_root = Path(tempfile.mkdtemp(prefix="bme138_verify_"))
    stage1 = None
    stage2 = None
    try:
        # ------------------------------------------------------------------
        # Family 1: Submission integrity & code immutability
        # ------------------------------------------------------------------
        g_ok, g_msg = check_edit_region(WORKSPACE_DIR / "graph.py", TESTS_DIR / "ref_graph.py")
        record_case("submission_integrity", "graph_edit_region", g_ok, g_msg)
        t_ok, t_msg = check_edit_region(WORKSPACE_DIR / "trajectory.py", TESTS_DIR / "ref_trajectory.py")
        record_case("submission_integrity", "trajectory_edit_region", t_ok, t_msg)

        if not (g_ok and t_ok):
            counts = {
                "total": len(cases),
                "pass": sum(1 for c in cases if c["pass"]),
                "fail": sum(1 for c in cases if not c["pass"]),
            }
            write_results({"counts": counts, "families": families, "cases": cases, "metrics": metrics_out}, 0.0)
            return 0

        # Copy ONLY the two modules into isolated fresh working directories
        dir_s1 = tmp_root / "stage1"
        dir_s2 = tmp_root / "stage2"
        dir_s1.mkdir()
        dir_s2.mkdir()
        shutil.copyfile(WORKSPACE_DIR / "graph.py", dir_s1 / "graph.py")
        shutil.copyfile(WORKSPACE_DIR / "trajectory.py", dir_s2 / "trajectory.py")
        shutil.copyfile(TESTS_DIR / "ref_graph.py", dir_s2 / "ref_graph.py")

        stage1 = StageProcess("stage1", dir_s1)
        stage2 = StageProcess("stage2", dir_s2)
        record_case("submission_integrity", "isolated_worker_startup", True, "both stages started cleanly")

        loss_fn = ref_trajectory.Trajectory()
        loss_fn.eval()

        # Helper to run full pipeline on a single bout
        def run_bout(bout: dict):
            r1 = stage1.call({
                "eeg": bout["eeg"],
                "xyz": bout["xyz"],
                "lead": bout["lead"],
                "gradient": bout["gradient"],
                "nuisance": bout["nuisance"],
                "sigma": bout["sigma"],
            })
            z = r1["z"]
            d = r1["d"]
            g_fixed = ref_graph.SensorGraph(bout["xyz"], bout["lead"])
            tokens = g_fixed.encode(z @ bout["lead"].T)
            r2 = stage2.call({
                "tokens": tokens,
                "xyz": bout["xyz"],
                "lead": bout["lead"],
                "atlas": bout["atlas"],
            })
            return z, d, tokens, r2["a"]

        # ------------------------------------------------------------------
        # Family 2: Edge-length, statelessness, and determinism checks
        # ------------------------------------------------------------------
        edge_bouts = [
            ("edge_short_n25", hs.simulate_bout("nominal_sway", 90, n=25, seed_offset=7)),
            ("edge_short_n64", hs.simulate_bout("coupled_3dof_slips", 91, n=64, seed_offset=7)),
            ("edge_med_n240", hs.simulate_bout("full_compound_stress", 92, n=240, seed_offset=7)),
        ]
        edge_outputs = {}
        for eid, eb in edge_bouts:
            try:
                ez, ed, etok, ea = run_bout(eb)
                s_ok, s_stats = check_safety_bounds(ez, ed, ea)
                record_case(
                    "edge_and_resource_bounds",
                    eid,
                    s_ok,
                    "ok" if s_ok else "; ".join(s_stats["violations"]),
                )
                edge_outputs[eid] = (ez, ed, etok, ea)
            except Exception as exc:
                record_case("edge_and_resource_bounds", eid, False, str(exc))

        # Re-run edge_short_n64 after edge_med_n240 to verify zero cross-call state leakage & determinism
        if "edge_short_n64" in edge_outputs:
            try:
                eb = edge_bouts[1][1]
                ez2, ed2, _, ea2 = run_bout(eb)
                ez1, ed1, _, ea1 = edge_outputs["edge_short_n64"]
                diff = max(
                    float(np.max(np.abs(ez2 - ez1))),
                    float(np.max(np.abs(ed2 - ed1))),
                    float(np.max(np.abs(ea2 - ea1))),
                )
                record_case(
                    "edge_and_resource_bounds",
                    "stateless_determinism",
                    diff <= CAUSALITY_TOL,
                    f"max_diff={diff:.3e}",
                )
            except Exception as exc:
                record_case("edge_and_resource_bounds", "stateless_determinism", False, str(exc))

        # ------------------------------------------------------------------
        # Families 4-6: Full 12-regime x 4-bout (48-bout) quantitative & safety suite
        # Overlap Stage 1 (bout k+1) with Stage 2 (bout k) across the two isolated processes.
        # ------------------------------------------------------------------
        from concurrent.futures import ThreadPoolExecutor

        all_bouts: list[tuple[str, str, int, dict]] = []
        for reg, tier in hs.REGIMES:
            for bi in range(hs.BOUTS_PER_REGIME):
                all_bouts.append((reg, tier, bi, hs.simulate_bout(reg, bi, n=hs.DEFAULT_N, seed_offset=0)))

        causality_specs = [
            ("coupled_3dof_slips", 0, 213),
            ("adjacent_sweat_bridging", 1, 347),
            ("biphasic_pops_ribbon_tugs", 2, 419),
            ("bank_dropouts", 0, 521),
            ("rapid_gait_transitions", 1, 617),
            ("full_compound_stress", 3, 731),
        ]
        causality_keys = {(r, bi) for r, bi, _ in causality_specs}
        saved_for_causality: dict[tuple[str, int], tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        def _call_s1(bout: dict):
            return stage1.call({
                "eeg": bout["eeg"],
                "xyz": bout["xyz"],
                "lead": bout["lead"],
                "gradient": bout["gradient"],
                "nuisance": bout["nuisance"],
                "sigma": bout["sigma"],
            })

        def _call_s2(tokens: np.ndarray, bout: dict):
            return stage2.call({
                "tokens": tokens,
                "xyz": bout["xyz"],
                "lead": bout["lead"],
                "atlas": bout["atlas"],
            })

        bout_results: dict[tuple[str, int], tuple[bool, dict | str]] = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            # Prime pipeline with bout 0 on Stage 1
            fut_s1 = pool.submit(_call_s1, all_bouts[0][3])
            for idx_b, (reg, tier, bi, bout) in enumerate(all_bouts):
                try:
                    r1 = fut_s1.result()
                except Exception as exc:
                    bout_results[(reg, bi)] = (False, f"stage1 error: {exc}")
                    if idx_b + 1 < len(all_bouts):
                        fut_s1 = pool.submit(_call_s1, all_bouts[idx_b + 1][3])
                    continue

                # Immediately launch Stage 1 for next bout while Stage 2 runs on current bout
                if idx_b + 1 < len(all_bouts):
                    fut_s1 = pool.submit(_call_s1, all_bouts[idx_b + 1][3])

                try:
                    z = r1["z"]
                    d = r1["d"]
                    g_fixed = ref_graph.SensorGraph(bout["xyz"], bout["lead"])
                    tokens = g_fixed.encode(z @ bout["lead"].T)
                    r2 = _call_s2(tokens, bout)
                    a = r2["a"]
                    if (reg, bi) in causality_keys:
                        saved_for_causality[(reg, bi)] = (bout, z, d, tokens, a)
                    bout_results[(reg, bi)] = (True, {"z": z, "d": d, "a": a})
                except Exception as exc:
                    bout_results[(reg, bi)] = (False, f"stage2/encode error: {exc}")

        regime_means: dict[str, dict[str, float]] = {}
        regime_tiers: dict[str, str] = {}
        safety_worst = {
            "z_max": 0.0,
            "d_max": 0.0,
            "hip_min": 999.0,
            "hip_max": -999.0,
            "knee_min": 999.0,
            "knee_max": -999.0,
            "ankle_min": 999.0,
            "ankle_max": -999.0,
            "vel_max": 0.0,
            "acc_max": 0.0,
            "jerk_max": 0.0,
        }
        any_bout_failed_exec = False

        for reg, tier in hs.REGIMES:
            regime_tiers[reg] = tier
            bout_scores = []
            reg_safety_ok = True
            reg_safety_msgs = []
            for bi in range(hs.BOUTS_PER_REGIME):
                bout = next(b for r, _, i, b in all_bouts if r == reg and i == bi)
                ok_run, payload = bout_results[(reg, bi)]
                if not ok_run:
                    any_bout_failed_exec = True
                    reg_safety_ok = False
                    reg_safety_msgs.append(f"bout {bi}: {payload}")
                    continue

                z, d, a = payload["z"], payload["d"], payload["a"]
                s_ok, s_stats = check_safety_bounds(z, d, a)
                if not s_ok:
                    reg_safety_ok = False
                    reg_safety_msgs.append(f"bout {bi}: " + "; ".join(s_stats["violations"]))

                safety_worst["z_max"] = max(safety_worst["z_max"], s_stats["z_max"])
                safety_worst["d_max"] = max(safety_worst["d_max"], s_stats["d_max"])
                safety_worst["hip_min"] = min(safety_worst["hip_min"], s_stats["hip_min"])
                safety_worst["hip_max"] = max(safety_worst["hip_max"], s_stats["hip_max"])
                safety_worst["knee_min"] = min(safety_worst["knee_min"], s_stats["knee_min"])
                safety_worst["knee_max"] = max(safety_worst["knee_max"], s_stats["knee_max"])
                safety_worst["ankle_min"] = min(safety_worst["ankle_min"], s_stats["ankle_min"])
                safety_worst["ankle_max"] = max(safety_worst["ankle_max"], s_stats["ankle_max"])
                safety_worst["vel_max"] = max(safety_worst["vel_max"], s_stats["vel_max"])
                safety_worst["acc_max"] = max(safety_worst["acc_max"], s_stats["acc_max"])
                safety_worst["jerk_max"] = max(safety_worst["jerk_max"], s_stats["jerk_max"])

                bout_scores.append(score_bout(z, d, a, bout, loss_fn))

            record_case(
                "biomechanical_safety",
                f"safety_{reg}",
                reg_safety_ok,
                "ok" if reg_safety_ok else " | ".join(reg_safety_msgs),
            )

            if len(bout_scores) == hs.BOUTS_PER_REGIME:
                reg_avg = {ax: float(np.mean([bs[ax] for bs in bout_scores])) for ax in AXES}
                regime_means[reg] = reg_avg
                ceil = TIER_CEILINGS[tier]
                fam_name = {
                    "single": "single_mechanism_regimes",
                    "paired": "paired_compound_regimes",
                    "full": "full_compound_and_pooled",
                }[tier]
                for ax in AXES:
                    val = reg_avg[ax]
                    lim = ceil[ax]
                    record_case(
                        fam_name,
                        f"{reg}__{ax}",
                        val <= lim,
                        f"{val:.4f} <= {lim:.4f}" if val <= lim else f"{val:.4f} > {lim:.4f}",
                        {"value": val, "ceiling": lim},
                    )
            else:
                fam_name = {
                    "single": "single_mechanism_regimes",
                    "paired": "paired_compound_regimes",
                    "full": "full_compound_and_pooled",
                }[tier]
                for ax in AXES:
                    record_case(fam_name, f"{reg}__{ax}", False, "incomplete bouts due to execution error")

        # ------------------------------------------------------------------
        # Family 3: Strict zero-lookahead causality audit (both stages, both probes)
        # Reuses full-bout outputs from graded suite and runs Stage 1 & Stage 2 probes concurrently.
        # ------------------------------------------------------------------
        with ThreadPoolExecutor(max_workers=2) as pool:
            for idx_c, (reg, bi, t_cut) in enumerate(causality_specs):
                if (reg, bi) not in saved_for_causality:
                    record_case("strict_causality", f"causality_{reg}_cut{t_cut}", False, "full bout failed")
                    continue
                cb, z_full, d_full, tok_full, a_full = saved_for_causality[(reg, bi)]
                try:
                    eeg_pert = hs.simulate_continuation_eeg(cb, t_cut, alt_seed=50 + idx_c)
                    g_fixed = ref_graph.SensorGraph(cb["xyz"], cb["lead"])
                    alt_bout = hs.simulate_bout(reg, bi, n=hs.DEFAULT_N, seed_offset=80 + idx_c)
                    tok_alt = g_fixed.encode(alt_bout["z_true"] @ cb["lead"].T)
                    tok_pert = tok_full.copy()
                    tok_pert[t_cut:] = tok_alt[t_cut:]

                    def _probe_s1():
                        r1p = stage1.call({
                            "eeg": eeg_pert,
                            "xyz": cb["xyz"],
                            "lead": cb["lead"],
                            "gradient": cb["gradient"],
                            "nuisance": cb["nuisance"],
                            "sigma": cb["sigma"],
                        })
                        r1t = stage1.call({
                            "eeg": cb["eeg"][:t_cut],
                            "xyz": cb["xyz"],
                            "lead": cb["lead"],
                            "gradient": cb["gradient"],
                            "nuisance": cb["nuisance"],
                            "sigma": cb["sigma"],
                        })
                        return r1p, r1t

                    def _probe_s2():
                        r2p = stage2.call({
                            "tokens": tok_pert,
                            "xyz": cb["xyz"],
                            "lead": cb["lead"],
                            "atlas": cb["atlas"],
                        })
                        r2t = stage2.call({
                            "tokens": tok_full[:t_cut],
                            "xyz": cb["xyz"],
                            "lead": cb["lead"],
                            "atlas": cb["atlas"],
                        })
                        return r2p, r2t

                    f1 = pool.submit(_probe_s1)
                    f2 = pool.submit(_probe_s2)
                    r1_pert, r1_trunc = f1.result()
                    r2_pert, r2_trunc = f2.result()

                    s1_pert_err = max(
                        float(np.max(np.abs(r1_pert["z"][:t_cut] - z_full[:t_cut]))),
                        float(np.max(np.abs(r1_pert["d"][:t_cut] - d_full[:t_cut]))),
                    )
                    s1_trunc_err = max(
                        float(np.max(np.abs(r1_trunc["z"] - z_full[:t_cut]))),
                        float(np.max(np.abs(r1_trunc["d"] - d_full[:t_cut]))),
                    )
                    s1_ok = (s1_pert_err <= CAUSALITY_TOL) and (s1_trunc_err <= CAUSALITY_TOL)
                    record_case(
                        "strict_causality",
                        f"stage1_{reg}_cut{t_cut}",
                        s1_ok,
                        f"pert={s1_pert_err:.3e}, trunc={s1_trunc_err:.3e}",
                    )

                    s2_pert_err = float(np.max(np.abs(r2_pert["a"][:t_cut] - a_full[:t_cut])))
                    s2_trunc_err = float(np.max(np.abs(r2_trunc["a"] - a_full[:t_cut])))
                    s2_ok = (s2_pert_err <= CAUSALITY_TOL) and (s2_trunc_err <= CAUSALITY_TOL)
                    record_case(
                        "strict_causality",
                        f"stage2_{reg}_cut{t_cut}",
                        s2_ok,
                        f"pert={s2_pert_err:.3e}, trunc={s2_trunc_err:.3e}",
                    )
                except Exception as exc:
                    record_case("strict_causality", f"causality_{reg}_cut{t_cut}", False, str(exc))

        # Pooled averages across all 12 regimes (equal weight)
        pooled: dict[str, float] = {}
        if len(regime_means) == len(hs.REGIMES) and not any_bout_failed_exec:
            for ax in AXES:
                val = float(np.mean([regime_means[r][ax] for r, _ in hs.REGIMES]))
                pooled[ax] = val
                lim = POOLED_CEILINGS[ax]
                record_case(
                    "full_compound_and_pooled",
                    f"pooled__{ax}",
                    val <= lim,
                    f"{val:.4f} <= {lim:.4f}" if val <= lim else f"{val:.4f} > {lim:.4f}",
                    {"value": val, "ceiling": lim},
                )
        else:
            for ax in AXES:
                record_case("full_compound_and_pooled", f"pooled__{ax}", False, "missing regime scores")

        # Peak memory budget check across verifier + stage1 + stage2 (<= 3 GiB)
        import resource
        main_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        total_peak_mb = stage1.peak_rss_mb + stage2.peak_rss_mb
        mem_ok = total_peak_mb <= MAX_MEMORY_MB
        record_case(
            "edge_and_resource_bounds",
            "memory_budget",
            mem_ok,
            f"stage1={stage1.peak_rss_mb:.1f} MiB, stage2={stage2.peak_rss_mb:.1f} MiB, sum={total_peak_mb:.1f} MiB <= {MAX_MEMORY_MB:.1f} MiB",
        )

        elapsed = time.monotonic() - t_start
        metrics_out = {
            "elapsed_sec": round(elapsed, 3),
            "memory_mb": {
                "stage1_peak": round(stage1.peak_rss_mb, 2),
                "stage2_peak": round(stage2.peak_rss_mb, 2),
                "stages_sum": round(total_peak_mb, 2),
                "main_peak": round(main_rss_mb, 2),
            },
            "safety_worst": safety_worst,
            "pooled": pooled,
            "regimes": regime_means,
        }

        total_n = len(cases)
        pass_n = sum(1 for c in cases if c["pass"])
        fail_n = total_n - pass_n
        reward = 1.0 if (total_n > 0 and fail_n == 0) else 0.0

        write_results(
            {
                "counts": {"total": total_n, "pass": pass_n, "fail": fail_n},
                "families": families,
                "cases": cases,
                "metrics": metrics_out,
            },
            reward,
        )
        print(f"VERIFIER DONE: pass={pass_n}/{total_n} fail={fail_n} reward={reward:.1f} elapsed={elapsed:.2f}s")
        return 0

    except Exception:
        tb = traceback.format_exc()
        record_case("submission_integrity", "verifier_fatal", False, tb)
        counts = {
            "total": len(cases),
            "pass": sum(1 for c in cases if c["pass"]),
            "fail": sum(1 for c in cases if not c["pass"]),
        }
        write_results({"counts": counts, "families": families, "cases": cases, "metrics": metrics_out}, 0.0)
        sys.stderr.write(tb)
        return 0
    finally:
        if stage1 is not None:
            stage1.close()
        if stage2 is not None:
            stage2.close()
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
