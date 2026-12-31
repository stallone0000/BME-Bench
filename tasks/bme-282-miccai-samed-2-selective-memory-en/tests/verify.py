"""Role B independent blind verifier for the streaming cardiac cine contour engine."""
from __future__ import annotations

import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
REF_DIR = TESTS_DIR / "ref"
WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

sys.path.insert(0, str(TESTS_DIR))
import phantom as ph  # noqa: E402

METRICS = ["wall_dice", "tail_mm", "cavity_area", "wall_area", "motion_mm"]
CEIL_POOLED = {
    "wall_dice": 0.02285,
    "tail_mm": 0.51,
    "cavity_area": 0.008,
    "wall_area": 0.0199,
    "motion_mm": 0.127,
}
CEIL_R0_10 = {
    "wall_dice": 0.033,
    "tail_mm": 0.73,
    "cavity_area": 0.011,
    "wall_area": 0.045,
    "motion_mm": 0.173,
}
CEIL_R11 = {
    "wall_dice": 0.047,
    "tail_mm": 1.2,
    "cavity_area": 0.014,
    "wall_area": 0.048,
    "motion_mm": 0.16,
}

REGIME_FAMILY = {
    0: "F3_clinical_regimes_anatomical",
    1: "F3_clinical_regimes_anatomical",
    2: "F3_clinical_regimes_anatomical",
    3: "F3_clinical_regimes_anatomical",
    4: "F4_clinical_regimes_kinematic",
    5: "F4_clinical_regimes_kinematic",
    6: "F5_clinical_regimes_acquisition",
    7: "F5_clinical_regimes_acquisition",
    8: "F5_clinical_regimes_acquisition",
    9: "F5_clinical_regimes_acquisition",
    10: "F6_clinical_regimes_proposals_and_compound",
    11: "F6_clinical_regimes_proposals_and_compound",
}

MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB


def _split_edit_region(text: str) -> tuple[bool, str, list[str], list[str]]:
    lines = text.splitlines()
    begins = [i for i, ln in enumerate(lines) if ln == "# BEGIN EDIT"]
    ends = [i for i, ln in enumerate(lines) if ln == "# END EDIT"]
    if len(begins) != 1 or len(ends) != 1:
        return False, f"expected single # BEGIN EDIT / # END EDIT, got {len(begins)}/{len(ends)}", [], []
    b, e = begins[0], ends[0]
    if b >= e:
        return False, "# BEGIN EDIT must appear before # END EDIT", [], []
    return True, "ok", lines[: b + 1], lines[e:]


def check_fixed_source(candidate_path: Path, ref_path: Path) -> tuple[bool, str]:
    if not candidate_path.is_file():
        return False, f"missing {candidate_path}"
    try:
        cand_text = candidate_path.read_text(encoding="utf-8")
    except Exception as exc:
        return False, f"unreadable {candidate_path}: {exc}"
    ref_text = ref_path.read_text(encoding="utf-8")
    ok_c, msg_c, c_pre, c_suf = _split_edit_region(cand_text)
    if not ok_c:
        return False, msg_c
    ok_r, msg_r, r_pre, r_suf = _split_edit_region(ref_text)
    assert ok_r, msg_r
    if c_pre != r_pre:
        return False, f"modified fixed source before # BEGIN EDIT in {candidate_path.name}"
    if c_suf != r_suf:
        return False, f"modified fixed source after # END EDIT in {candidate_path.name}"
    return True, "fixed regions match pristine source"


def check_hard_geometry(pred_f32: np.ndarray) -> tuple[bool, str]:
    c = np.asarray(pred_f32, dtype=np.float32).astype(np.float64)
    if c.shape != (33, 2, 48):
        return False, f"bad shape {c.shape}"
    if not np.isfinite(c).all():
        return False, "non-finite contour value"
    cmin = float(c.min())
    cmax = float(c.max())
    if cmin < 4.0 or cmax > 43.0:
        return False, f"radius out of [4,43]: [{cmin:.6f}, {cmax:.6f}]"
    min_thick = float((c[:, 1, :] - c[:, 0, :]).min())
    if min_thick < 2.0:
        return False, f"thickness {min_thick:.6f} < 2.0"
    max_jump = float(np.abs(np.roll(c, -1, axis=2) - c).max())
    if max_jump > 4.0:
        return False, f"angular jump {max_jump:.6f} > 4.0"
    return True, "ok"


def score_study(pred_f32: np.ndarray, gt_f64: np.ndarray) -> dict[str, np.ndarray]:
    p = np.asarray(pred_f32, dtype=np.float32).astype(np.float64)
    g = np.asarray(gt_f64, dtype=np.float64)
    s_fac = np.pi / 48.0

    a = p[1:, 0, :]
    b = p[1:, 1, :]
    x = g[1:, 0, :]
    y = g[1:, 1, :]

    a2, b2 = a * a, b * b
    x2, y2 = x * x, y * y

    C = s_fac * np.sum(a2, axis=1)
    W = s_fac * np.sum(b2 - a2, axis=1)
    Cs = s_fac * np.sum(x2, axis=1)
    Ws = s_fac * np.sum(y2 - x2, axis=1)

    inter = np.maximum(0.0, np.minimum(b2, y2) - np.maximum(a2, x2))
    I = s_fac * np.sum(inter, axis=1)

    wall_dice = 1.0 - 2.0 * I / (W + Ws)
    abs_err = np.abs(p[1:] - g[1:]).reshape(32, 96)
    tail_mm = np.mean(np.sort(abs_err, axis=1)[:, -10:], axis=1)
    cavity_area = np.abs(C / Cs - 1.0)
    wall_area = np.abs(W / Ws - 1.0)

    pred_disp = p[1:] - p[:-1]
    true_disp = g[1:] - g[:-1]
    motion_mm = np.mean(np.abs(pred_disp - true_disp), axis=(1, 2))

    return {
        "wall_dice": wall_dice,
        "tail_mm": tail_mm,
        "cavity_area": cavity_area,
        "wall_area": wall_area,
        "motion_mm": motion_mm,
    }


def _clean_env(isolated_dir: Path) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(isolated_dir),
        "PYTHONPATH": str(isolated_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "PYTHONHASHSEED": "0",
    }
    return env


def _read_exact(stream, nbytes: int) -> bytes:
    chunks = []
    got = 0
    while got < nbytes:
        chunk = stream.read(nbytes - got)
        if not chunk:
            break
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def run_streaming_studies(
    isolated_dir: Path,
    studies: list[dict],
    timeout_sec: float = 240.0,
) -> tuple[bool, str, list[np.ndarray], int]:
    """Run pristine stream.py in an isolated subprocess, streaming 1 frame at a time (zero lookahead)."""
    n_studies = len(studies)
    proc = subprocess.Popen(
        [sys.executable, str(isolated_dir / "stream.py"), str(n_studies)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(isolated_dir),
        env=_clean_env(isolated_dir),
    )
    outputs: list[np.ndarray] = []
    t_start = time.monotonic()
    out_nbytes = 2 * 48 * 4
    try:
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        for s_idx, st in enumerate(studies):
            study_out = np.zeros((33, 2, 48), dtype=np.float32)
            for t in range(33):
                if time.monotonic() - t_start > timeout_sec:
                    proc.kill()
                    proc.wait(timeout=5)
                    return False, f"timeout after {timeout_sec:.1f}s at study {s_idx} frame {t}", outputs, 0
                pkt = np.empty(1 + 48 * 50, dtype="<f4")
                pkt[0] = np.float32(st["phases"][t])
                pkt[1:-96] = st["images"][t].reshape(-1).astype("<f4")
                pkt[-96:] = st["hints"][t].reshape(-1).astype("<f4")
                try:
                    proc.stdin.write(pkt.tobytes())
                    proc.stdin.flush()
                except BrokenPipeError:
                    err = proc.stderr.read().decode("utf-8", errors="replace")[-1000:]
                    proc.wait(timeout=5)
                    return False, f"broken pipe at study {s_idx} frame {t}: {err}", outputs, 0
                raw = _read_exact(proc.stdout, out_nbytes)
                if len(raw) != out_nbytes:
                    err = proc.stderr.read().decode("utf-8", errors="replace")[-1000:]
                    proc.wait(timeout=5)
                    return False, f"short read ({len(raw)}/{out_nbytes}B) at study {s_idx} frame {t}: {err}", outputs, 0
                study_out[t] = np.frombuffer(raw, dtype="<f4").reshape(2, 48).copy()
            outputs.append(study_out)

        proc.stdin.close()
        extra = proc.stdout.read()
        stderr_txt = proc.stderr.read().decode("utf-8", errors="replace")
        rc = proc.wait(timeout=max(5.0, timeout_sec - (time.monotonic() - t_start)))
        ru_children = resource.getrusage(resource.RUSAGE_CHILDREN)
        peak_rss_kib = int(ru_children.ru_maxrss)
        if rc != 0:
            return False, f"stream.py exited with rc={rc}: {stderr_txt[-1000:]}", outputs, peak_rss_kib
        if extra:
            return False, f"unexpected trailing stdout ({len(extra)} bytes)", outputs, peak_rss_kib
        return True, "ok", outputs, peak_rss_kib
    except Exception as exc:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
        return False, f"streaming exception: {exc}", outputs, 0


def run_upstream_and_purity_probe(isolated_dir: Path, study_a: dict, study_b: dict) -> tuple[dict, dict]:
    """Run isolated probe checking upstream PyTorch hooks + hook-level purity (no hidden state)."""
    probe_code = r"""
import json, sys
import numpy as np
import torch
torch.set_num_threads(1)

import adapter
import bank
import stream

data = np.load(sys.argv[1])
phases_a, imgs_a, hints_a = data["pa"], data["ia"], data["ha"]
phases_b, imgs_b, hints_b = data["pb"], data["ib"], data["hb"]

counts = {"temporal_forward": 0, "select_mem": 0, "update_mem": 0}
orig_fwd = adapter.TemporalAdapter.forward
orig_sel = bank.select_memory_by_similarity_and_iou
orig_upd = bank.update_memory_bank

def wrapped_fwd(self, x):
    counts["temporal_forward"] += 1
    return orig_fwd(self, x)

def wrapped_sel(*args, **kwargs):
    counts["select_mem"] += 1
    return orig_sel(*args, **kwargs)

def wrapped_upd(*args, **kwargs):
    counts["update_mem"] += 1
    return orig_upd(*args, **kwargs)

adapter.TemporalAdapter.forward = wrapped_fwd
bank.select_memory_by_similarity_and_iou = wrapped_sel
bank.update_memory_bank = wrapped_upd

frames_a = [(float(phases_a[t]), imgs_a[t], hints_a[t]) for t in range(33)]
outs_a = np.stack(list(stream.track(frames_a)), axis=0)
counts_snap = dict(counts)

# Hook-level purity check: call rank, decode, eviction on X, then Y, then X again (in inference mode)
with torch.inference_mode():
    layer = adapter.make_filter()
    f_x = adapter.encode(layer, imgs_a[11], imgs_a[12])
    f_y = adapter.encode(layer, imgs_b[14], imgs_b[15])
    hist_x = [
        (0, float(phases_a[0]), hints_a[0].copy(), 10.0),
        (2, float(phases_a[2]), outs_a[2].copy(), 1.5),
        (4, float(phases_a[4]), outs_a[4].copy(), 2.2),
        (6, float(phases_a[6]), outs_a[6].copy(), 1.8),
        (8, float(phases_a[8]), outs_a[8].copy(), 2.0),
        (9, float(phases_a[9]), outs_a[9].copy(), 2.5),
        (10, float(phases_a[10]), outs_a[10].copy(), 2.7),
        (11, float(phases_a[11]), outs_a[11].copy(), 3.0),
    ]
    hist_y = [
        (0, float(phases_b[0]), hints_b[0].copy(), 10.0),
        (3, float(phases_b[3]), hints_b[3].copy(), 0.5),
        (5, float(phases_b[5]), hints_b[5].copy(), -1.0),
        (7, float(phases_b[7]), hints_b[7].copy(), 0.2),
        (10, float(phases_b[10]), hints_b[10].copy(), 1.2),
        (12, float(phases_b[12]), hints_b[12].copy(), 1.5),
        (13, float(phases_b[13]), hints_b[13].copy(), 2.1),
        (14, float(phases_b[14]), hints_b[14].copy(), 0.9),
    ]
    sc_x = np.linspace(0.5, 1.5, 8, dtype=np.float32)
    sc_y = np.linspace(1.3, 0.2, 8, dtype=np.float32)
    sim_x = np.linspace(0.9, 0.99, 8, dtype=np.float32)
    sim_y = np.linspace(0.98, 0.85, 8, dtype=np.float32)

    r1 = np.asarray(bank.rank(12, float(phases_a[12]), f_x.copy(), hints_a[12].copy(), [tuple(h) for h in hist_x], sc_x.copy()), dtype=np.float64)
    _  = bank.rank(15, float(phases_b[15]), f_y.copy(), hints_b[15].copy(), [tuple(h) for h in hist_y], sc_y.copy())
    _  = bank.rank(12, float(phases_b[15]), f_y.copy(), hints_b[15].copy(), [tuple(h) for h in hist_y], sc_y.copy())
    r2 = np.asarray(bank.rank(12, float(phases_a[12]), f_x.copy(), hints_a[12].copy(), [tuple(h) for h in hist_x], sc_x.copy()), dtype=np.float64)

    f_chk, h_chk = f_x.copy(), hints_a[12].copy()
    hist_chk = [(fi, ph_i, c.copy(), lg) for fi, ph_i, c, lg in hist_x[-3:]]
    c1, l1 = adapter.decode(12, float(phases_a[12]), f_chk, h_chk, hist_chk)
    inputs_unmutated = bool(
        np.array_equal(f_chk, f_x)
        and np.array_equal(h_chk, hints_a[12])
        and all(np.array_equal(hist_chk[i][2], hist_x[-3:][i][2]) for i in range(3))
    )
    _      = adapter.decode(15, float(phases_b[15]), f_y.copy(), hints_b[15].copy(), [tuple(h) for h in hist_y[-3:]])
    _      = adapter.decode(12, float(phases_b[15]), f_y.copy(), hints_b[15].copy(), [tuple(h) for h in hist_y[-3:]])
    c2, l2 = adapter.decode(12, float(phases_a[12]), f_x.copy(), hints_a[12].copy(), [tuple(h) for h in hist_x[-3:]])

    c1_arr = np.asarray(c1, dtype=np.float32)
    c2_arr = np.asarray(c2, dtype=np.float32)

    p1, b1 = bank.eviction(12, float(phases_a[12]), c1_arr.copy(), float(l1), [tuple(h) for h in hist_x], sim_x.copy())
    _      = bank.eviction(15, float(phases_b[15]), hints_b[15].copy(), 0.5, [tuple(h) for h in hist_y], sim_y.copy())
    _      = bank.eviction(12, float(phases_b[15]), hints_b[15].copy(), 0.5, [tuple(h) for h in hist_y], sim_y.copy())
    p2, b2 = bank.eviction(12, float(phases_a[12]), c1_arr.copy(), float(l1), [tuple(h) for h in hist_x], sim_x.copy())

    p1_arr = np.asarray(p1, dtype=np.float64)
    p2_arr = np.asarray(p2, dtype=np.float64)

res = {
    "counts": counts_snap,
    "rank_pure": bool(r1.shape == (8,) and np.isfinite(r1).all() and np.array_equal(r1, r2)),
    "decode_pure": bool(inputs_unmutated and c1_arr.shape == (2, 48) and np.isfinite(c1_arr).all() and np.array_equal(c1_arr, c2_arr) and float(l1) == float(l2) and -10.0 <= float(l1) <= 10.0),
    "eviction_pure": bool(p1_arr.shape == (8,) and np.isfinite(p1_arr).all() and np.isfinite(float(b1)) and np.array_equal(p1_arr, p2_arr) and float(b1) == float(b2)),
}
print(json.dumps(res))
"""
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
        npz_path = tf.name
    try:
        np.savez(
            npz_path,
            pa=study_a["phases"],
            ia=study_a["images"],
            ha=study_a["hints"],
            pb=study_b["phases"],
            ib=study_b["images"],
            hb=study_b["hints"],
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, npz_path],
            cwd=str(isolated_dir),
            env=_clean_env(isolated_dir),
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout)[-800:]
            return (
                {"passed": False, "detail": f"probe crashed (rc={proc.returncode}): {err}"},
                {"passed": False, "detail": "skipped due to probe crash"},
            )
        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
        payload = json.loads(lines[-1])
        c = payload["counts"]
        ok_up = (c["temporal_forward"] == 33 and c["select_mem"] == 32 and c["update_mem"] == 33)
        up_res = {
            "passed": ok_up,
            "detail": f"calls={c} (expected 33/32/33)",
        }
        ok_pure = bool(payload["rank_pure"] and payload["decode_pure"] and payload["eviction_pure"])
        pure_res = {
            "passed": ok_pure,
            "detail": f"rank={payload['rank_pure']} decode={payload['decode_pure']} eviction={payload['eviction_pure']}",
        }
        return up_res, pure_res
    except Exception as exc:
        return (
            {"passed": False, "detail": f"probe error: {exc}"},
            {"passed": False, "detail": f"probe error: {exc}"},
        )
    finally:
        try:
            os.unlink(npz_path)
        except OSError:
            pass


def main() -> int:
    t0 = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cases: list[dict] = []

    def add_case(family: str, name: str, passed: bool, detail: str, value=None, ceiling=None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if value is not None:
            entry["value"] = float(value)
        if ceiling is not None:
            entry["ceiling"] = float(ceiling)
        cases.append(entry)

    # --- Family 0: Integration & Anti-bypass ---
    ok_ad, msg_ad = check_fixed_source(WORKSPACE / "adapter.py", REF_DIR / "adapter.py")
    ok_bk, msg_bk = check_fixed_source(WORKSPACE / "bank.py", REF_DIR / "bank.py")
    add_case("F0_integration_and_anti_bypass", "adapter_markers_and_fixed_source", ok_ad, msg_ad)
    add_case("F0_integration_and_anti_bypass", "bank_markers_and_fixed_source", ok_bk, msg_bk)

    metrics_summary = {"pooled": {}, "regimes": {}}
    isolated_dir = Path(tempfile.mkdtemp(prefix="bme_verify_"))

    try:
        if not (ok_ad and ok_bk):
            add_case("F0_integration_and_anti_bypass", "upstream_engine_execution_probe", False, "skipped: fixed source check failed")
        else:
            # Copy ONLY verified adapter.py, bank.py, and pristine ref/stream.py into isolated dir
            shutil.copy2(WORKSPACE / "adapter.py", isolated_dir / "adapter.py")
            shutil.copy2(WORKSPACE / "bank.py", isolated_dir / "bank.py")
            shutil.copy2(REF_DIR / "stream.py", isolated_dir / "stream.py")
            initial_files = set(os.listdir(isolated_dir))

            # Generate hidden workloads deterministically with unseen seeds
            studies_by_regime = {
                r: [ph.generate_study(r, s, master_seed=20261231) for s in range(10)]
                for r in range(12)
            }
            edge_studies = ph.generate_edge_case_studies(master_seed=20261999)
            probe_a = studies_by_regime[0][0]
            probe_b = studies_by_regime[11][0]

            # Upstream hook execution + hook-level purity
            up_res, pure_res = run_upstream_and_purity_probe(isolated_dir, probe_a, probe_b)
            add_case("F0_integration_and_anti_bypass", "upstream_engine_execution_probe", up_res["passed"], up_res["detail"])

            # --- Family 1: Purity, Determinism, Zero-Lookahead & Resource Budget ---
            ok_pipe, msg_pipe, pipe_outs, rss1 = run_streaming_studies(
                isolated_dir, [probe_a, probe_b, probe_a], timeout_sec=90.0
            )
            add_case("F1_purity_determinism_and_causality", "zero_lookahead_streaming_pipe", ok_pipe, msg_pipe)
            if ok_pipe and len(pipe_outs) == 3:
                det_ok = bool(np.array_equal(pipe_outs[0], pipe_outs[2]))
                max_diff = float(np.max(np.abs(pipe_outs[0].astype(np.float64) - pipe_outs[2].astype(np.float64))))
                add_case(
                    "F1_purity_determinism_and_causality",
                    "study_isolation_determinism",
                    det_ok,
                    f"exact_equal={det_ok}, max_abs_diff={max_diff:.3e}",
                )
            else:
                add_case("F1_purity_determinism_and_causality", "study_isolation_determinism", False, "skipped: pipe failed")

            add_case("F1_purity_determinism_and_causality", "hook_level_purity_no_hidden_state", pure_res["passed"], pure_res["detail"])

            # --- Family 2: Adversarial Edge Cases & Hard Geometry ---
            ok_edge, msg_edge, edge_outs, rss2 = run_streaming_studies(isolated_dir, edge_studies, timeout_sec=90.0)
            for idx, est in enumerate(edge_studies):
                ename = est["edge_name"]
                if not ok_edge or idx >= len(edge_outs):
                    add_case("F2_edge_cases_and_hard_geometry", ename, False, f"stream failed: {msg_edge}")
                else:
                    g_ok, g_msg = check_hard_geometry(edge_outs[idx])
                    add_case("F2_edge_cases_and_hard_geometry", ename, g_ok, g_msg)

            # --- Families 3-7: Full 12-Regime Evaluation (120 independent studies) ---
            all_studies = [studies_by_regime[r][s] for r in range(12) for s in range(10)]
            ok_main, msg_main, main_outs, rss3 = run_streaming_studies(isolated_dir, all_studies, timeout_sec=360.0)

            peak_rss = max(rss1, rss2, rss3)
            after_files = set(os.listdir(isolated_dir))
            extra_files = sorted(after_files - initial_files)
            clean_ok = (len(extra_files) == 0) and (peak_rss <= MAX_RSS_KIB)
            add_case(
                "F1_purity_determinism_and_causality",
                "workspace_cleanliness_and_memory_budget",
                clean_ok,
                f"extra_files={extra_files}, peak_rss_mib={peak_rss / 1024.0:.1f} (limit 3072.0)",
            )

            if not ok_main or len(main_outs) != 120:
                for r in range(12):
                    fam = REGIME_FAMILY[r]
                    rname = ph.REGIME_NAMES[r]
                    add_case(fam, f"{rname}_hard_geometry", False, f"main stream failed: {msg_main}")
                    for m in METRICS:
                        add_case(fam, f"{rname}_{m}", False, f"main stream failed: {msg_main}")
                for m in METRICS:
                    add_case("F7_pooled_quantitative_sla", f"pooled_{m}", False, f"main stream failed: {msg_main}")
            else:
                regime_means = {}
                for r in range(12):
                    fam = REGIME_FAMILY[r]
                    rname = ph.REGIME_NAMES[r]
                    ceil = CEIL_R11 if r == 11 else CEIL_R0_10
                    acc = {m: [] for m in METRICS}
                    reg_geom_ok = True
                    reg_geom_msg = "all 10 studies x 33 frames passed"
                    for s in range(10):
                        idx = r * 10 + s
                        pred = main_outs[idx]
                        st = studies_by_regime[r][s]
                        g_ok, g_msg = check_hard_geometry(pred)
                        if not g_ok and reg_geom_ok:
                            reg_geom_ok = False
                            reg_geom_msg = f"study {s}: {g_msg}"
                        sc = score_study(pred, st["gt"])
                        for m in METRICS:
                            acc[m].append(sc[m])
                    add_case(fam, f"{rname}_hard_geometry", reg_geom_ok, reg_geom_msg)
                    regime_means[r] = {m: float(np.mean(np.concatenate(acc[m]))) for m in METRICS}
                    metrics_summary["regimes"][rname] = regime_means[r]
                    for m in METRICS:
                        val = regime_means[r][m]
                        lim = ceil[m]
                        passed = bool(reg_geom_ok and np.isfinite(val) and (val <= lim))
                        hr = (lim - val) / lim * 100.0 if np.isfinite(val) else -999.0
                        add_case(
                            fam,
                            f"{rname}_{m}",
                            passed,
                            f"{val:.6f} <= {lim:.6f} (headroom {hr:+.1f}%)",
                            value=val,
                            ceiling=lim,
                        )

                for m in METRICS:
                    val = float(np.mean([regime_means[r][m] for r in range(12)]))
                    lim = CEIL_POOLED[m]
                    passed = bool(np.isfinite(val) and (val <= lim))
                    hr = (lim - val) / lim * 100.0 if np.isfinite(val) else -999.0
                    metrics_summary["pooled"][m] = {"value": val, "ceiling": lim, "headroom_pct": hr}
                    add_case(
                        "F7_pooled_quantitative_sla",
                        f"pooled_{m}",
                        passed,
                        f"{val:.6f} <= {lim:.6f} (headroom {hr:+.1f}%)",
                        value=val,
                        ceiling=lim,
                    )
    finally:
        shutil.rmtree(isolated_dir, ignore_errors=True)

    # Aggregate families & counts
    families: dict[str, dict] = {}
    for c in cases:
        f = c["family"]
        if f not in families:
            families[f] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[f]["total"] += 1
        if c["passed"]:
            families[f]["pass"] += 1
        else:
            families[f]["fail"] += 1
            families[f]["passed"] = False

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0
    elapsed = time.monotonic() - t0

    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "families": families,
        "metrics": metrics_summary,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(f"VERIFIER SUMMARY: pass={n_pass}/{n_total} fail={n_fail} reward={reward:.1f} elapsed={elapsed:.2f}s")
    for fname, fstats in families.items():
        print(f"  {fname:44s}: {fstats['pass']}/{fstats['total']} ({'PASS' if fstats['passed'] else 'FAIL'})")
    if metrics_summary["pooled"]:
        print("POOLED METRICS:")
        for m in METRICS:
            p = metrics_summary["pooled"][m]
            print(f"  {m:12s}: {p['value']:.6f} / {p['ceiling']:.6f} (headroom {p['headroom_pct']:+.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
