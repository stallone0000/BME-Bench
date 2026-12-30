"""Blind independent grader for bme-237-ismb-fast-and-scalable-wasserstein."""
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

from gen_plates import (
    N_CELLS,
    N_GATES,
    PLATES_PER_REGIME,
    REGIMES,
    forward_probs_from_mu,
    generate_plate,
)

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
SUBPROCESS_TIMEOUT_SEC = 480.0
MEMORY_LIMIT_MIB = 3072.0
HARD_TOL = 1e-8

# Byte-for-byte SHA-256 of immutable shipped files from CONTRACT.md / PUBLIC-HANDOFF.md
IMMUTABLE_SHA256 = {
    "panel/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "panel/geometry.py": "68c56ab0cc32f5e9dea38fd09253d789283fbbc371a659c1e7f012647bbfce63",
    "panel/layers.py": "8795ca06479be21902ff7b69fbba075ab4854982a90792ff6f886c88872ceeae",
    "panel/models.py": "c2d5a38abe48cb3803748605b52afbd70efc8871936e630359beb69dbd19335c",
    "run.py": "5c2e3caaa7251030be7498353a62633a922a385b7617263378884ba3f704e22a",
}

CEIL_POOLED = {
    "Cell": 0.01625,
    "Mean": 0.00546,
    "Local": 0.00392,
    "Dose": 0.00968,
    "Detector": 0.00448,
}

CEIL_REGIME = {
    "Cell": 0.02000,
    "Mean": 0.00620,
    "Local": 0.00478,
    "Dose": 0.01327,
    "Detector": 0.00512,
}

METRICS = ("Cell", "Mean", "Local", "Dose", "Detector")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_dir_hashes(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = sha256_file(p)
    return out


def read_proc_rss_mib(pid: int) -> float:
    """Read current VmHWM (peak RSS) and VmRSS in MiB from /proc/<pid>/status."""
    try:
        txt = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return 0.0
    peak_kb = 0.0
    for line in txt.splitlines():
        if line.startswith(("VmHWM:", "VmRSS:")):
            parts = line.split()
            if len(parts) >= 2:
                peak_kb = max(peak_kb, float(parts[1]))
    return peak_kb / 1024.0


def eval_phi_scores(geom, y: np.ndarray) -> np.ndarray:
    """Compute exact -phi(y) for shape (G, D, N, 48) -> (G, D, N) without autograd."""
    shape = y.shape[:-1]
    flat = torch.as_tensor(y.reshape(-1, 48), dtype=torch.float64, device=geom.device)
    with torch.no_grad():
        vals = -geom.phi(flat).cpu().numpy().reshape(shape)
    return vals


def write_outputs(cases, families, extra_meta=None):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    all_pass = (n_total > 0 and n_fail == 0)
    payload = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
    }
    if extra_meta:
        payload["meta"] = extra_meta
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text("1.0\n" if all_pass else "0.0\n")
    return all_pass


def add_case(cases, families, family, name, passed, detail):
    passed = bool(passed)
    cases.append({"family": family, "name": name, "passed": passed, "detail": detail})
    fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
    fam["total"] += 1
    if passed:
        fam["pass"] += 1
    else:
        fam["fail"] += 1


def main():
    t_start = time.monotonic()
    workdir = Path(sys.argv[1])
    stage_dir = workdir / "stage"
    plates_dir = workdir / "plates"
    out_dir = workdir / "outputs"
    stage_dir.mkdir(parents=True, exist_ok=True)
    plates_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    families = {}
    meta = {}

    # 1. Immutable file integrity check
    imm_ok = True
    imm_issues = []
    for rel, expected in IMMUTABLE_SHA256.items():
        p = WORKSPACE / rel
        if not p.is_file():
            imm_ok = False
            imm_issues.append(f"missing:{rel}")
        else:
            got = sha256_file(p)
            if got != expected:
                imm_ok = False
                imm_issues.append(f"modified:{rel}")
    ot_src = WORKSPACE / "panel/ot.py"
    if not ot_src.is_file():
        imm_ok = False
        imm_issues.append("missing:panel/ot.py")
    add_case(
        cases, families, "integrity_and_interface", "immutable_files_sha256",
        imm_ok, "OK" if imm_ok else "; ".join(imm_issues),
    )

    if not imm_ok:
        write_outputs(cases, families, {"abort_reason": "immutable_files_check_failed"})
        return

    # 2. Stage ONLY shipped panel Python files + run.py (ignore all extra workspace files)
    (stage_dir / "panel").mkdir(parents=True, exist_ok=True)
    for rel in list(IMMUTABLE_SHA256.keys()) + ["panel/ot.py"]:
        shutil.copy2(WORKSPACE / rel, stage_dir / rel)
    pre_stage_hashes = snapshot_dir_hashes(stage_dir)
    pre_ws_panel_hashes = snapshot_dir_hashes(WORKSPACE / "panel")

    # Import Geometry & cayley from the verified staged package
    sys.path.insert(0, str(stage_dir))
    from panel.geometry import Geometry
    from panel.layers import cayley

    # 3. Structural interface & anti-bypass check in isolated subprocess
    iface_ok = True
    iface_msg = "OK"
    iface_code = """
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from panel.geometry import Geometry
from panel.ot import Transport
assert issubclass(Transport, Geometry), "Transport does not subclass Geometry"
rng = np.random.default_rng(777)
mini = dict(
    x=rng.uniform(2.0, 3.0, (1, 6, 48)),
    dose=np.exp(np.linspace(-2.0, 2.0, 9)),
    mix=np.full((3, 5), 0.2),
    edge=np.tile(np.arange(23.0) * 0.2, (1, 2, 1)),
    reporter=np.ones((1, 48)) / np.sqrt(48.0),
    bias=np.zeros(1),
    sigma=np.full((1, 2), 0.3),
    counts=np.ones((1, 3, 2, 24), dtype=np.int64),
)
for idx_l, sz in enumerate([48, 1]):
    mini[f"layers.{idx_l}.weight"] = rng.normal(size=(sz, 48))
    mini[f"layers.{idx_l}.bias"] = np.zeros(sz)
    mini[f"layers.{idx_l}.alpha"] = np.array(1.0)
g_ref = Geometry(mini)
t_obj = Transport(mini)
assert isinstance(t_obj, Geometry), "Transport instance is not Geometry"
assert hasattr(t_obj, "score") and hasattr(t_obj, "direction") and hasattr(t_obj, "phi"), "missing Geometry attrs"
assert np.allclose(t_obj.score, g_ref.score, atol=1e-12, rtol=0.0), "altered Geometry.score"
assert np.allclose(t_obj.direction, g_ref.direction, atol=1e-12, rtol=0.0), "altered Geometry.direction"
zstep = np.full((1, 9, 6), 0.25, dtype=np.float64)
assert np.allclose(t_obj.transport(zstep), g_ref.transport(zstep), atol=1e-12, rtol=0.0), "altered Geometry.transport"
"""
    try:
        chk = subprocess.run(
            [sys.executable, "-c", iface_code, str(stage_dir)],
            capture_output=True, text=True, timeout=20,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1"},
        )
        if chk.returncode != 0:
            iface_ok = False
            iface_msg = (chk.stderr or chk.stdout or f"rc={chk.returncode}").strip()[-400:]
    except Exception as exc:
        iface_ok = False
        iface_msg = f"interface check error: {type(exc).__name__}: {exc}"

    add_case(cases, families, "integrity_and_interface", "ot_transport_interface", iface_ok, iface_msg)
    if not iface_ok:
        write_outputs(cases, families, {"abort_reason": "interface_check_failed"})
        return

    # Make staged package read-only to prevent writes during candidate run
    for root_p, dirs, files in os.walk(stage_dir, topdown=False):
        for fn in files:
            os.chmod(Path(root_p) / fn, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.chmod(root_p, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)

    # 4. Generate 36 hidden plates deterministically (interleaved across 12 regimes)
    t_gen0 = time.monotonic()
    plate_records = []
    # Interleave: rep 0 across R01..R12, rep 1 across R01..R12, rep 2 across R01..R12
    # Unique fixed Role-B seed schedule (never colliding with smoke.py seed=9)
    idx_counter = 0
    for rep in range(PLATES_PER_REGIME):
        for reg_idx, (reg_name, cfg) in enumerate(REGIMES):
            seed = 237000 + rep * 100 + reg_idx * 7 + 3
            plate, s_true, P_true = generate_plate(seed, cfg, Geometry, cayley)
            src_path = plates_dir / f"plate_{idx_counter:02d}.npz"
            dst_path = out_dir / f"pred_{idx_counter:02d}.npy"
            np.savez(src_path, **plate)
            plate_records.append({
                "idx": idx_counter,
                "reg_idx": reg_idx,
                "reg_name": reg_name,
                "rep": rep,
                "seed": seed,
                "src": src_path,
                "dst": dst_path,
                "plate": plate,
                "s_true": s_true,
                "P_true": P_true,
            })
            idx_counter += 1
    meta["plate_gen_sec"] = round(time.monotonic() - t_gen0, 3)

    # 5. Run ONE isolated Python subprocess via staged run.py on all 36 plates
    cmd = [sys.executable, str(stage_dir / "run.py")]
    for rec in plate_records:
        cmd.extend([str(rec["src"]), str(rec["dst"])])

    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    # Ensure candidate runs from an isolated empty cwd (never relying on extra /workspace files)
    run_cwd = workdir / "run_cwd"
    run_cwd.mkdir(parents=True, exist_ok=True)

    t_sub0 = time.monotonic()
    timed_out = False
    peak_rss_mib = 0.0
    rc = None
    stderr_tail = ""
    proc = subprocess.Popen(
        cmd,
        cwd=str(run_cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        while True:
            peak_rss_mib = max(peak_rss_mib, read_proc_rss_mib(proc.pid))
            rc = proc.poll()
            if rc is not None:
                break
            if time.monotonic() - t_sub0 > SUBPROCESS_TIMEOUT_SEC:
                timed_out = True
                proc.kill()
                break
            time.sleep(0.1)
        _, stderr_txt = proc.communicate(timeout=10)
        stderr_tail = (stderr_txt or "")[-1000:]
    except Exception as exc:
        try:
            proc.kill()
        except Exception:
            pass
        stderr_tail = f"subprocess runner error: {exc}"
        rc = -1
    sub_sec = time.monotonic() - t_sub0

    # Also check RUSAGE_CHILDREN peak RSS (in KiB on Linux)
    try:
        import resource
        ru_mib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
        peak_rss_mib = max(peak_rss_mib, ru_mib)
    except Exception:
        pass

    meta["subprocess_sec"] = round(sub_sec, 3)
    meta["peak_rss_mib"] = round(peak_rss_mib, 2)

    # Restore write bit on stage_dir so cleanup works cleanly, after verifying no writes occurred
    post_stage_hashes = snapshot_dir_hashes(stage_dir)
    post_ws_panel_hashes = snapshot_dir_hashes(WORKSPACE / "panel")
    for root_p, dirs, files in os.walk(stage_dir):
        os.chmod(root_p, stat.S_IRWXU)
        for fn in files:
            os.chmod(Path(root_p) / fn, stat.S_IRUSR | stat.S_IWUSR)

    no_writes_ok = (post_stage_hashes == pre_stage_hashes) and (post_ws_panel_hashes == pre_ws_panel_hashes)
    sub_exit_ok = (not timed_out) and (rc == 0)
    timeout_ok = (not timed_out) and (sub_sec <= SUBPROCESS_TIMEOUT_SEC)
    mem_ok = (peak_rss_mib <= MEMORY_LIMIT_MIB)

    add_case(
        cases, families, "integrity_and_interface", "isolated_subprocess_exit",
        sub_exit_ok, f"rc={rc}" + (f" stderr={stderr_tail}" if not sub_exit_ok and stderr_tail else ""),
    )
    add_case(
        cases, families, "integrity_and_interface", "subprocess_timeout",
        timeout_ok, f"elapsed={sub_sec:.2f}s limit={SUBPROCESS_TIMEOUT_SEC:.0f}s",
    )
    add_case(
        cases, families, "integrity_and_interface", "memory_budget",
        mem_ok, f"peak_rss={peak_rss_mib:.1f}MiB limit={MEMORY_LIMIT_MIB:.0f}MiB",
    )
    add_case(
        cases, families, "integrity_and_interface", "no_package_writes",
        no_writes_ok, "OK" if no_writes_ok else "package files modified or created during run",
    )

    # 6. Evaluate hard validity & quantitative metrics on all 36 plates
    fmt_ok = True
    fmt_errs = []
    range_ok = True
    min_s_all, max_s_all = np.inf, -np.inf
    dose_mono_ok = True
    min_dose_diff = np.inf
    marker_ok = True
    min_marker_all = np.inf
    rank_ok = True
    min_rank_diff = np.inf

    # Store per-regime gate metrics: regime_idx -> metric -> list of 480 gate scores
    regime_gate_scores = [
        {m: [] for m in METRICS} for _ in range(len(REGIMES))
    ]
    can_score_all = True

    for rec in plate_records:
        dst = rec["dst"]
        if not dst.is_file():
            fmt_ok = False
            can_score_all = False
            fmt_errs.append(f"plate_{rec['idx']:02d}:missing")
            continue
        try:
            s_pred = np.load(dst, allow_pickle=False)
        except Exception as exc:
            fmt_ok = False
            can_score_all = False
            fmt_errs.append(f"plate_{rec['idx']:02d}:load_err({type(exc).__name__})")
            continue
        if (
            type(s_pred) is not np.ndarray
            or s_pred.dtype != np.float64
            or s_pred.shape != (N_GATES, 9, N_CELLS)
            or not np.isfinite(s_pred).all()
        ):
            fmt_ok = False
            can_score_all = False
            fmt_errs.append(
                f"plate_{rec['idx']:02d}:bad_array(dtype={getattr(s_pred, 'dtype', None)},shape={getattr(s_pred, 'shape', None)})"
            )
            continue

        # Hard validity checks (no clamping!)
        p_min_s = float(np.min(s_pred))
        p_max_s = float(np.max(s_pred))
        min_s_all = min(min_s_all, p_min_s)
        max_s_all = max(max_s_all, p_max_s)
        if p_min_s < -HARD_TOL or p_max_s > 6.0 + HARD_TOL:
            range_ok = False

        p_dose_diff = float(np.min(np.diff(s_pred, axis=1)))
        min_dose_diff = min(min_dose_diff, p_dose_diff)
        if p_dose_diff < -HARD_TOL:
            dose_mono_ok = False

        plate = rec["plate"]
        geom = Geometry(plate)
        y_pred = geom.transport(s_pred)
        p_min_y = float(np.min(y_pred))
        min_marker_all = min(min_marker_all, p_min_y)
        if p_min_y < -HARD_TOL:
            marker_ok = False

        # Exact final scores via -phi(y_pred)
        final_scores = eval_phi_scores(geom, y_pred)  # (G, 9, N)
        order = np.argsort(geom.score, axis=1, kind="stable")
        fs_ordered = np.take_along_axis(final_scores, order[:, None, :], axis=2)
        p_rank_diff = float(np.min(np.diff(fs_ordered, axis=2)))
        min_rank_diff = min(min_rank_diff, p_rank_diff)
        if p_rank_diff < -HARD_TOL:
            rank_ok = False

        # Quantitative gate-level metrics
        s_true = rec["s_true"]
        P_true = rec["P_true"]
        e = s_pred - s_true  # (G, 9, N)
        direction = geom.direction

        cell_g = np.sqrt(np.mean(e * e, axis=(1, 2)))
        delta_mean = np.einsum("gdn,gnm->gdm", e, direction) / N_CELLS
        mean_g = np.sqrt(np.mean(np.sum(delta_mean * delta_mean, axis=2), axis=1))
        e_ord = np.take_along_axis(e, order[:, None, :], axis=2)
        local_g = np.sqrt(np.mean(np.diff(e_ord, axis=2) ** 2, axis=(1, 2)))
        dose_g = np.sqrt(np.mean(np.diff(e, axis=1) ** 2, axis=(1, 2)))

        # Detector Hellinger distance using exact -phi(y_pred[:, 0::2]) and reporter . y_pred[:, 0::2] + bias
        mu0_obs = final_scores[:, 0::2, :]
        mu1_obs = np.einsum("gm,gdnm->gdn", plate["reporter"], y_pred[:, 0::2, :, :]) + plate["bias"][:, None, None]
        P_pred = forward_probs_from_mu(mu0_obs, mu1_obs, plate["mix"], plate["edge"], plate["sigma"])
        det_g = np.sqrt(0.5 * np.mean(np.sum((np.sqrt(P_pred) - np.sqrt(P_true)) ** 2, axis=3), axis=(1, 2)))

        r_dict = regime_gate_scores[rec["reg_idx"]]
        r_dict["Cell"].append(cell_g)
        r_dict["Mean"].append(mean_g)
        r_dict["Local"].append(local_g)
        r_dict["Dose"].append(dose_g)
        r_dict["Detector"].append(det_g)

    add_case(
        cases, families, "hard_validity", "output_format_finite",
        fmt_ok, "OK" if fmt_ok else "; ".join(fmt_errs[:5]),
    )
    add_case(
        cases, families, "hard_validity", "distance_range",
        can_score_all and range_ok,
        f"min={min_s_all:.6g} max={max_s_all:.6g} allowed=[-1e-8, 6+1e-8]" if can_score_all else "unscored",
    )
    add_case(
        cases, families, "hard_validity", "dose_monotonicity",
        can_score_all and dose_mono_ok,
        f"min_diff={min_dose_diff:.6g} allowed>=-1e-8" if can_score_all else "unscored",
    )
    add_case(
        cases, families, "hard_validity", "marker_nonnegativity",
        can_score_all and marker_ok,
        f"min_y={min_marker_all:.6g} allowed>=-1e-8" if can_score_all else "unscored",
    )
    add_case(
        cases, families, "hard_validity", "phenotype_rank_order",
        can_score_all and rank_ok,
        f"min_rank_diff={min_rank_diff:.6g} allowed>=-1e-8" if can_score_all else "unscored",
    )

    # 7. Per-regime and pooled SLAs
    regime_summary = {}
    regime_scores_arr = {m: [] for m in METRICS}

    for reg_idx, (reg_name, _cfg) in enumerate(REGIMES):
        r_dict = regime_gate_scores[reg_idx]
        reg_m = {}
        for m in METRICS:
            if len(r_dict[m]) == PLATES_PER_REGIME and can_score_all:
                vals = np.concatenate(r_dict[m])
                assert vals.shape == (PLATES_PER_REGIME * N_GATES,)
                score_val = float(np.mean(vals))
                ceil = CEIL_REGIME[m]
                passed = (score_val <= ceil)
                hr = (1.0 - score_val / ceil) * 100.0
                reg_m[m] = score_val
                regime_scores_arr[m].append(score_val)
                add_case(
                    cases, families, reg_name, f"{reg_name}_{m}",
                    passed, f"score={score_val:.6f} ceiling={ceil:.5f} headroom={hr:+.2f}%",
                )
            else:
                reg_m[m] = None
                add_case(cases, families, reg_name, f"{reg_name}_{m}", False, "unscored")
        regime_summary[reg_name] = reg_m

    pooled_summary = {}
    for m in METRICS:
        if len(regime_scores_arr[m]) == len(REGIMES) and can_score_all:
            arr = np.array(regime_scores_arr[m], dtype=np.float64)
            pooled_val = float(np.sqrt(np.mean(arr * arr)))
            ceil = CEIL_POOLED[m]
            passed = (pooled_val <= ceil)
            hr = (1.0 - pooled_val / ceil) * 100.0
            pooled_summary[m] = {"score": pooled_val, "ceiling": ceil, "headroom_pct": round(hr, 2)}
            add_case(
                cases, families, "pooled_slas", f"pooled_{m}",
                passed, f"score={pooled_val:.6f} ceiling={ceil:.5f} headroom={hr:+.2f}%",
            )
        else:
            pooled_summary[m] = None
            add_case(cases, families, "pooled_slas", f"pooled_{m}", False, "unscored")

    meta["total_verify_sec"] = round(time.monotonic() - t_start, 3)
    meta["pooled"] = pooled_summary
    meta["regimes"] = regime_summary

    all_pass = write_outputs(cases, families, meta)
    print(f"Verification complete: pass={all_pass} ({sum(c['passed'] for c in cases)}/{len(cases)}), total={meta['total_verify_sec']}s, sub={meta['subprocess_sec']}s, rss={meta['peak_rss_mib']}MiB")


if __name__ == "__main__":
    main()
