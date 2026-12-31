"""Independent blind grader for cuff calibration benchmark."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phantom_gen as pg

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
TESTS_DIR = Path(__file__).resolve().parent

# Exact frozen SHA-256 digests of public files and read-only prefixes from CONTRACT.md
FROZEN_FULL_SHA256 = {
    "pipeline.py": "9777b6152f8f8d623c36acc21294952b15dfd4e87fd8e93e01b9a4028f0aa4cc",
    "smoke.py": "fe35c0ab34860cd954249493258527c255c88541499eefa3e0f3cf01dbdf7767",
}
FROZEN_PREFIX_SPECS = {
    "steering.py": (b"def calibrate(", 2236, "5d1e366795dca55d2e71721c0b0a6a7dcca0335a7bb5cb1877ccbd2dbf783dfd"),
    "selectivity.py": (b"def excitability(", 5703, "ac6d74c65bfe66092947cc2583bb1ee236d8aa9fafc6856fed9ed621f171fc8f"),
}

# Contract limits
POOLED_LIMITS = {
    "drive": 0.00340,
    "threshold": 0.00727,
    "miss": 0.00127,
    "false": 0.000775,
    "curve": 0.00918,
}
WORST_LIMITS = {
    "drive": 0.00380,
    "threshold": 0.00846,
    "miss_priority": 0.00131,
    "false_priority": 0.00110,
    "curve": 0.00967,
}

PROBE_TIMEOUT_SEC = 120.0
BATCH_TIMEOUT_SEC = 480.0
TOTAL_TIMEOUT_SEC = 600.0
MAX_RSS_KIB = 3_145_728  # 3 GiB
MAX_NPZ_BYTES = 65536


def _run_subprocess_tracked(cmd: list[str], cwd: Path, timeout_sec: float, env: dict[str, str]):
    """Run command in its own process group, measuring exact wall time and peak child RSS (KiB)."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    timed_out = False
    rss_kib = 0
    exit_code = -1
    try:
        while True:
            pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
            if pid == proc.pid:
                rss_kib = int(rusage.ru_maxrss)
                if os.WIFEXITED(status):
                    exit_code = os.WEXITSTATUS(status)
                elif os.WIFSIGNALED(status):
                    exit_code = -os.WTERMSIG(status)
                break
            if (time.perf_counter() - t0) > timeout_sec:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, status, rusage = os.wait4(proc.pid, 0)
                rss_kib = int(rusage.ru_maxrss)
                exit_code = -9
                break
            time.sleep(0.05)
    finally:
        out_b = proc.stdout.read() if proc.stdout else b""
        err_b = proc.stderr.read() if proc.stderr else b""
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
    elapsed = time.perf_counter() - t0
    return {
        "returncode": exit_code,
        "timed_out": timed_out,
        "elapsed_sec": elapsed,
        "rss_kib": rss_kib,
        "stdout": out_b.decode("utf-8", errors="replace")[-4000:],
        "stderr": err_b.decode("utf-8", errors="replace")[-4000:],
    }


def _check_integrity() -> tuple[bool, list[dict]]:
    cases = []
    for fname, expected_sha in FROZEN_FULL_SHA256.items():
        p = WORKSPACE / fname
        if not p.is_file() or p.is_symlink():
            cases.append({"name": f"frozen_{fname}", "passed": False, "detail": "missing or symlink"})
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        ok = actual == expected_sha
        cases.append({
            "name": f"frozen_{fname}",
            "passed": ok,
            "detail": "exact match" if ok else f"sha256 mismatch: {actual} != {expected_sha}",
        })

    for fname, (marker, exp_len, exp_sha) in FROZEN_PREFIX_SPECS.items():
        p = WORKSPACE / fname
        if not p.is_file() or p.is_symlink():
            cases.append({"name": f"prefix_{fname}", "passed": False, "detail": "missing or symlink"})
            continue
        data = p.read_bytes()
        idx = data.find(marker)
        if idx < 0:
            cases.append({"name": f"prefix_{fname}", "passed": False, "detail": f"missing {marker.decode()!r}"})
            continue
        pref = data[:idx]
        sha = hashlib.sha256(pref).hexdigest()
        ok = (idx == exp_len) and (sha == exp_sha)
        cases.append({
            "name": f"prefix_{fname}",
            "passed": ok,
            "detail": "prefix exact match" if ok else f"prefix mismatch (len={idx}/{exp_len}, sha={sha})",
        })
    return all(c["passed"] for c in cases), cases


def _load_and_validate_npz(path: Path, E: int, F: int):
    if not path.is_file():
        return None, f"missing output file {path.name}"
    fsize = path.stat().st_size
    if fsize > MAX_NPZ_BYTES:
        return None, f"NPZ size {fsize} > {MAX_NPZ_BYTES}"
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for info in zf.infolist():
                if info.compress_type != zipfile.ZIP_STORED:
                    return None, f"compressed NPZ entry {info.filename}"
        with np.load(path, allow_pickle=False) as d:
            out = {k: d[k] for k in d.files}
    except Exception as exc:
        return None, f"failed to load NPZ: {type(exc).__name__}: {exc}"

    expected = {"mix": (E, 4), "gain": (E, 20), "rho": (F,), "tau": (F,)}
    if set(out.keys()) != set(expected.keys()):
        return None, f"keys {sorted(out.keys())} != {sorted(expected.keys())}"
    for k, shp in expected.items():
        arr = out[k]
        if arr.dtype != np.float64 or arr.shape != shp or not np.all(np.isfinite(arr)):
            return None, f"invalid {k}: dtype={arr.dtype}, shape={arr.shape}, finite={bool(np.all(np.isfinite(arr)))}"
    mix, gain, rho, tau = out["mix"], out["gain"], out["rho"], out["tau"]
    if np.any(mix < 0.0) or np.any(mix > 1.0) or float(np.max(np.abs(mix.sum(axis=1) - 1.0))) > 1e-7:
        return None, "mix bounds/normalization violated"
    if np.any(gain < 0.2) or np.any(gain > 3.5) or float(np.max(np.abs(gain.mean(axis=1) - 1.0))) > 1e-7:
        return None, "gain bounds/normalization violated"
    if np.any(rho < 0.5) or np.any(rho > 180.0):
        return None, "rho bounds violated"
    if np.any(tau < 15.0) or np.any(tau > 1200.0):
        return None, "tau bounds violated"
    return out, None


def _score_preparation(study: dict, truth: dict, pred: dict) -> dict[str, float]:
    bank, offsets = pg.load_af_ref(study["xyz"], study["lengths"], study["ve"])
    D_true = pg.drives_ref(bank, offsets, truth["mix"], truth["gain"], truth["test_pattern"])
    D_pred = pg.drives_ref(bank, offsets, pred["mix"], pred["gain"], truth["test_pattern"])

    T_true = pg.thresholds_ref(D_true, truth["test_width"], truth["rho"], truth["tau"])
    T_pred = pg.thresholds_ref(D_pred, truth["test_width"], pred["rho"], pred["tau"])

    # 1. Drive
    drive = float(np.sqrt(np.sum((D_pred - D_true) ** 2) / np.sum(D_true ** 2)))

    # 2-4. Threshold, Miss, False on log(clip(T, 0.025, 6.4))
    lo = float(np.log(0.025))
    hi = float(np.log(6.4))
    x = np.log(np.clip(T_true, 0.025, 6.4))
    x_hat = np.log(np.clip(T_pred, 0.025, 6.4))
    threshold = float(np.sqrt(np.mean((x_hat - x) ** 2)))
    miss = float(np.sum(np.maximum(x_hat - x, 0.0)) / np.sum(hi - x))
    false_pos = float(np.sum(np.maximum(x - x_hat, 0.0)) / np.sum(x - lo))

    # 5. Curve on unclipped thresholds across 17 geomspace amplitudes
    amps = np.geomspace(0.025, 6.4, 17)
    branch = study["branch"]
    m0 = branch == 0
    m1 = branch == 1

    act_true = T_true[..., None] <= amps  # (E, F, M_test, 17)
    act_pred = T_pred[..., None] <= amps

    R0_t = act_true[:, m0, :, :].mean(axis=1)
    R1_t = act_true[:, m1, :, :].mean(axis=1)
    R0_p = act_pred[:, m0, :, :].mean(axis=1)
    R1_p = act_pred[:, m1, :, :].mean(axis=1)

    R_true = np.stack([R0_t, R1_t], axis=0)
    R_pred = np.stack([R0_p, R1_p], axis=0)

    denom_t = R0_t + R1_t
    S_true = np.zeros_like(denom_t)
    nz_t = denom_t > 0.0
    S_true[nz_t] = (R1_t[nz_t] - R0_t[nz_t]) / denom_t[nz_t]

    denom_p = R0_p + R1_p
    S_pred = np.zeros_like(denom_p)
    nz_p = denom_p > 0.0
    S_pred[nz_p] = (R1_p[nz_p] - R0_p[nz_p]) / denom_p[nz_p]

    sel_mask = denom_t >= 0.4
    mse_R = float(np.mean((R_pred - R_true) ** 2))
    mse_S = float(np.mean((S_pred[sel_mask] - S_true[sel_mask]) ** 2))
    curve = float(np.sqrt(0.5 * mse_R + 0.5 * mse_S))

    return {
        "drive": drive,
        "threshold": threshold,
        "miss": miss,
        "false": false_pos,
        "curve": curve,
    }


def main() -> None:
    t_start = time.perf_counter()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    })

    families: dict[str, dict] = {}
    all_cases: list[dict] = []
    tmpdir = Path(tempfile.mkdtemp(prefix="bme257_verify_"))

    try:
        # Family 0: Code integrity & prefix check
        integ_ok, integ_cases = _check_integrity()
        families["integrity_and_contract"] = {
            "passed": integ_ok,
            "total": len(integ_cases),
            "pass": sum(1 for c in integ_cases if c["passed"]),
            "fail": sum(1 for c in integ_cases if not c["passed"]),
        }
        all_cases.extend([{"family": "integrity_and_contract", **c} for c in integ_cases])

        # Family 1: Interface probes (public fixture + 2 full-size probes + immutability + determinism)
        probe_report_path = tmpdir / "probe_report.json"
        probe_run = _run_subprocess_tracked(
            [sys.executable, str(TESTS_DIR / "probe_runner.py"), str(probe_report_path)],
            cwd=WORKSPACE,
            timeout_sec=PROBE_TIMEOUT_SEC,
            env=env,
        )
        probe_cases = []
        if probe_report_path.is_file():
            try:
                pr = json.loads(probe_report_path.read_text())
                probe_cases = pr.get("cases", [])
            except Exception as exc:
                probe_cases = [{"name": "probe_report_parse", "passed": False, "detail": str(exc)}]
        else:
            probe_cases = [{
                "name": "probe_subprocess",
                "passed": False,
                "detail": f"rc={probe_run['returncode']} timeout={probe_run['timed_out']} stderr={probe_run['stderr'][-500:]}",
            }]
        probe_res_ok = (not probe_run["timed_out"]) and (probe_run["returncode"] == 0) and (probe_run["rss_kib"] <= MAX_RSS_KIB)
        probe_cases.append({
            "name": "probe_resource_gate",
            "passed": probe_res_ok,
            "detail": f"elapsed={probe_run['elapsed_sec']:.2f}s/{PROBE_TIMEOUT_SEC:.0f}s rss={probe_run['rss_kib']}KiB/{MAX_RSS_KIB}KiB rc={probe_run['returncode']}",
        })
        probe_ok = all(c["passed"] for c in probe_cases)
        families["interface_probes"] = {
            "passed": probe_ok,
            "elapsed_sec": round(probe_run["elapsed_sec"], 3),
            "rss_kib": probe_run["rss_kib"],
            "total": len(probe_cases),
            "pass": sum(1 for c in probe_cases if c["passed"]),
            "fail": sum(1 for c in probe_cases if not c["passed"]),
        }
        all_cases.extend([{"family": "interface_probes", **c} for c in probe_cases])

        # Families 2..7: 6 Hidden Regimes x 16 Preparations = 96 Studies via fixed pipeline.py
        batch_dir = tmpdir / "batch"
        batch_dir.mkdir()
        scored_items = pg.generate_all_scored()
        for idx, (_, _, study, _) in enumerate(scored_items):
            np.savez(batch_dir / f"input_{idx:03d}.npz", **study)

        batch_run = _run_subprocess_tracked(
            [sys.executable, str(WORKSPACE / "pipeline.py"), str(batch_dir)],
            cwd=WORKSPACE,
            timeout_sec=BATCH_TIMEOUT_SEC,
            env=env,
        )
        batch_res_ok = (not batch_run["timed_out"]) and (batch_run["returncode"] == 0) and (batch_run["rss_kib"] <= MAX_RSS_KIB)

        regime_metrics: dict[int, list[dict[str, float]]] = {r: [] for r in range(6)}
        regime_valid_counts = {r: 0 for r in range(6)}

        for idx, (r_idx, p_idx, study, truth) in enumerate(scored_items):
            r_name = pg.REGIME_SPECS[r_idx]["name"]
            out_path = batch_dir / f"out_{idx:03d}.npz"
            pred, err = _load_and_validate_npz(out_path, E=3, F=72)
            if err is not None:
                all_cases.append({
                    "family": r_name,
                    "name": f"{r_name}_prep_{p_idx:02d}",
                    "passed": False,
                    "detail": err,
                })
                continue
            metrics = _score_preparation(study, truth, pred)
            regime_metrics[r_idx].append(metrics)
            regime_valid_counts[r_idx] += 1
            all_cases.append({
                "family": r_name,
                "name": f"{r_name}_prep_{p_idx:02d}",
                "passed": True,
                "metrics": {k: round(v, 7) for k, v in metrics.items()},
            })

        regime_means = {}
        all_regimes_complete = all(regime_valid_counts[r] == 16 for r in range(6))

        for r_idx, spec in enumerate(pg.REGIME_SPECS):
            r_name = spec["name"]
            ms = regime_metrics[r_idx]
            if len(ms) == 16:
                rm = {k: float(np.mean([m[k] for m in ms])) for k in ("drive", "threshold", "miss", "false", "curve")}
                rm["miss_priority"] = (2.0 * rm["miss"] + rm["false"]) / 3.0
                rm["false_priority"] = (rm["miss"] + 2.0 * rm["false"]) / 3.0
                regime_means[r_idx] = rm
                reg_pass = (
                    rm["drive"] <= WORST_LIMITS["drive"]
                    and rm["threshold"] <= WORST_LIMITS["threshold"]
                    and rm["miss_priority"] <= WORST_LIMITS["miss_priority"]
                    and rm["false_priority"] <= WORST_LIMITS["false_priority"]
                    and rm["curve"] <= WORST_LIMITS["curve"]
                )
            else:
                rm = None
                reg_pass = False
            families[r_name] = {
                "passed": reg_pass,
                "valid_preps": len(ms),
                "total": 16,
                "pass": len(ms) if reg_pass else 0,
                "fail": 0 if reg_pass else 16,
                "means": rm,
            }

        # Pooled & Worst-regime SLA checks
        sla_cases = []
        pooled_summary = {}
        worst_summary = {}
        if all_regimes_complete:
            for k in ("drive", "threshold", "miss", "false", "curve"):
                val = float(np.mean([regime_means[r][k] for r in range(6)]))
                pooled_summary[k] = val
                lim = POOLED_LIMITS[k]
                ok = val <= lim
                headroom_pct = 100.0 * (lim - val) / lim
                sla_cases.append({
                    "name": f"pooled_{k}",
                    "passed": ok,
                    "value": val,
                    "limit": lim,
                    "headroom_pct": round(headroom_pct, 2),
                })
            for k in ("drive", "threshold", "miss_priority", "false_priority", "curve"):
                val = float(max(regime_means[r][k] for r in range(6)))
                worst_summary[k] = val
                lim = WORST_LIMITS[k]
                ok = val <= lim
                headroom_pct = 100.0 * (lim - val) / lim
                sla_cases.append({
                    "name": f"worst_{k}",
                    "passed": ok,
                    "value": val,
                    "limit": lim,
                    "headroom_pct": round(headroom_pct, 2),
                })
        else:
            for k in ("drive", "threshold", "miss", "false", "curve"):
                sla_cases.append({"name": f"pooled_{k}", "passed": False, "detail": "incomplete batch outputs"})
            for k in ("drive", "threshold", "miss_priority", "false_priority", "curve"):
                sla_cases.append({"name": f"worst_{k}", "passed": False, "detail": "incomplete batch outputs"})

        sla_ok = all(c["passed"] for c in sla_cases)
        families["pooled_and_worst_slas"] = {
            "passed": sla_ok,
            "total": len(sla_cases),
            "pass": sum(1 for c in sla_cases if c["passed"]),
            "fail": sum(1 for c in sla_cases if not c["passed"]),
            "pooled": pooled_summary,
            "worst": worst_summary,
        }
        all_cases.extend([{"family": "pooled_and_worst_slas", **c} for c in sla_cases])

        # Resource gates
        total_elapsed = time.perf_counter() - t_start
        res_cases = [
            {
                "name": "batch_execution_gate",
                "passed": batch_res_ok,
                "detail": f"elapsed={batch_run['elapsed_sec']:.2f}s/{BATCH_TIMEOUT_SEC:.0f}s rss={batch_run['rss_kib']}KiB/{MAX_RSS_KIB}KiB rc={batch_run['returncode']} timeout={batch_run['timed_out']}",
            },
            {
                "name": "total_verifier_time_gate",
                "passed": total_elapsed <= TOTAL_TIMEOUT_SEC,
                "detail": f"total={total_elapsed:.2f}s/{TOTAL_TIMEOUT_SEC:.0f}s",
            },
        ]
        if not batch_res_ok and batch_run["stderr"]:
            res_cases[0]["stderr_tail"] = batch_run["stderr"][-800:]
        res_ok = all(c["passed"] for c in res_cases)
        families["resource_gates"] = {
            "passed": res_ok,
            "batch_elapsed_sec": round(batch_run["elapsed_sec"], 3),
            "batch_rss_kib": batch_run["rss_kib"],
            "total_elapsed_sec": round(total_elapsed, 3),
            "total": len(res_cases),
            "pass": sum(1 for c in res_cases if c["passed"]),
            "fail": sum(1 for c in res_cases if not c["passed"]),
        }
        all_cases.extend([{"family": "resource_gates", **c} for c in res_cases])

        all_passed = all(f["passed"] for f in families.values())
        n_pass = sum(1 for c in all_cases if c["passed"])
        n_total = len(all_cases)
        results = {
            "reward": 1.0 if all_passed else 0.0,
            "counts": {
                "total": n_total,
                "pass": n_pass,
                "fail": n_total - n_pass,
            },
            "families": families,
            "cases": all_cases,
        }
        (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        (LOG_DIR / "reward.txt").write_text("1.0\n" if all_passed else "0.0\n")

        # Concise summary to stdout
        print(f"REWARD={1.0 if all_passed else 0.0} pass={n_pass}/{n_total} elapsed={total_elapsed:.2f}s")
        for fname, fobj in families.items():
            print(f"  [{fname}] passed={fobj['passed']}")
        if pooled_summary:
            print("  POOLED:", {k: round(v, 6) for k, v in pooled_summary.items()})
            print("  WORST: ", {k: round(v, 6) for k, v in worst_summary.items()})
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
