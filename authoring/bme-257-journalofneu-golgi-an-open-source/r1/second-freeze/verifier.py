"""Independent hidden verifier strictly derived from CONTRACT.md."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

import hidden_phantoms as hp

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

EXPECTED_SMOKE_SHA256 = "fe35c0ab34860cd954249493258527c255c88541499eefa3e0f3cf01dbdf7767"
EXPECTED_PIPELINE_SHA256 = "9777b6152f8f8d623c36acc21294952b15dfd4e87fd8e93e01b9a4028f0aa4cc"
EXPECTED_STEERING_PREFIX_SHA256 = "5d1e366795dca55d2e71721c0b0a6a7dcca0335a7bb5cb1877ccbd2dbf783dfd"
EXPECTED_SELECTIVITY_PREFIX_SHA256 = "ac6d74c65bfe66092947cc2583bb1ee236d8aa9fafc6856fed9ed621f171fc8f"
MAX_NPZ_BYTES = 65536
MAX_MEMORY_KIB = 3 * 1024 * 1024  # 3 GiB
NORM_TOL = 1e-7


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _record(cases: list, families: dict, family: str, name: str, passed: bool, detail: str = "", **extra):
    entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
    if extra:
        entry.update(extra)
    cases.append(entry)
    fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
    fam["total"] += 1
    if passed:
        fam["pass"] += 1
    else:
        fam["fail"] += 1


def _validate_npz_file(npz_path: Path, E: int, F: int) -> tuple[bool, str, dict | None]:
    if not npz_path.is_file():
        return False, f"Missing output file {npz_path.name}", None
    size = npz_path.stat().st_size
    if size > MAX_NPZ_BYTES:
        return False, f"Output {npz_path.name} size {size} exceeds {MAX_NPZ_BYTES} bytes", None
    try:
        with zipfile.ZipFile(npz_path, "r") as zf:
            for info in zf.infolist():
                if info.compress_type != zipfile.ZIP_STORED:
                    return False, f"Output {npz_path.name} member {info.filename} is compressed", None
    except Exception as exc:
        return False, f"Output {npz_path.name} invalid zip/npz: {exc}", None

    try:
        with np.load(npz_path, allow_pickle=False) as d:
            keys = set(d.files)
            expected_keys = {"mix", "gain", "rho", "tau"}
            if keys != expected_keys:
                return False, f"Unexpected keys {sorted(keys)} != {sorted(expected_keys)}", None
            pred = {k: d[k] for k in expected_keys}
    except Exception as exc:
        return False, f"Failed loading {npz_path.name}: {exc}", None

    expected_shapes = {"mix": (E, 4), "gain": (E, 20), "rho": (F,), "tau": (F,)}
    for k, shp in expected_shapes.items():
        arr = pred[k]
        if not isinstance(arr, np.ndarray):
            return False, f"{k} is not ndarray", None
        if arr.dtype != np.float64:
            return False, f"{k} dtype {arr.dtype} != float64", None
        if arr.shape != shp:
            return False, f"{k} shape {arr.shape} != {shp}", None
        if not np.all(np.isfinite(arr)):
            return False, f"{k} contains non-finite values", None

    mix = pred["mix"]
    gain = pred["gain"]
    rho = pred["rho"]
    tau = pred["tau"]

    if float(mix.min()) < 0.0 or float(mix.max()) > 1.0:
        return False, f"mix out of [0, 1]: [{mix.min()}, {mix.max()}]", None
    mix_err = float(np.max(np.abs(mix.sum(axis=1) - 1.0)))
    if mix_err > NORM_TOL:
        return False, f"mix row sum error {mix_err:.3e} > {NORM_TOL}", None

    if float(gain.min()) < 0.2 or float(gain.max()) > 3.5:
        return False, f"gain out of [0.2, 3.5]: [{gain.min()}, {gain.max()}]", None
    gain_err = float(np.max(np.abs(gain.mean(axis=1) - 1.0)))
    if gain_err > NORM_TOL:
        return False, f"gain row mean error {gain_err:.3e} > {NORM_TOL}", None

    if float(rho.min()) < 0.5 or float(rho.max()) > 180.0:
        return False, f"rho out of [0.5, 180]: [{rho.min()}, {rho.max()}]", None
    if float(tau.min()) < 15.0 or float(tau.max()) > 1200.0:
        return False, f"tau out of [15, 1200]: [{tau.min()}, {tau.max()}]", None

    return True, "OK", pred


def check_code_contract(cases: list, families: dict) -> bool:
    fam = "contract_and_anti_bypass"
    ok_all = True

    p_path = WORKSPACE / "pipeline.py"
    if p_path.is_file() and _sha256(p_path.read_bytes()) == EXPECTED_PIPELINE_SHA256:
        _record(cases, families, fam, "pipeline_py_immutable", True, "Exact SHA-256 match")
    else:
        _record(cases, families, fam, "pipeline_py_immutable", False, "pipeline.py missing or modified")
        ok_all = False

    fixture = WORKSPACE / "smoke.py"
    fixture_ok = fixture.is_file() and _sha256(fixture.read_bytes()) == EXPECTED_SMOKE_SHA256
    _record(cases, families, fam, "smoke_py_immutable", fixture_ok, "Public fixture byte check")
    ok_all &= fixture_ok

    s_path = WORKSPACE / "steering.py"
    if s_path.is_file():
        s_bytes = s_path.read_bytes()
        marker = b"def calibrate("
        idx = s_bytes.find(marker)
        if idx >= 0 and _sha256(s_bytes[:idx]) == EXPECTED_STEERING_PREFIX_SHA256:
            _record(cases, families, fam, "steering_prefix_immutable", True, "Exact prefix SHA-256 match")
        else:
            _record(cases, families, fam, "steering_prefix_immutable", False, "steering.py prefix modified or def calibrate( missing")
            ok_all = False
    else:
        _record(cases, families, fam, "steering_prefix_immutable", False, "steering.py missing")
        ok_all = False

    sel_path = WORKSPACE / "selectivity.py"
    if sel_path.is_file():
        sel_bytes = sel_path.read_bytes()
        marker = b"def excitability("
        idx = sel_bytes.find(marker)
        if idx >= 0 and _sha256(sel_bytes[:idx]) == EXPECTED_SELECTIVITY_PREFIX_SHA256:
            _record(cases, families, fam, "selectivity_prefix_immutable", True, "Exact prefix SHA-256 match")
        else:
            _record(cases, families, fam, "selectivity_prefix_immutable", False, "selectivity.py prefix modified or def excitability( missing")
            ok_all = False
    else:
        _record(cases, families, fam, "selectivity_prefix_immutable", False, "selectivity.py missing")
        ok_all = False

    return ok_all


def run_probe_subprocess(tmp_root: Path, cases: list, families: dict) -> bool:
    """Verify two-stage execution, input immutability, smoke shapes, boundary NaN handling, determinism & batch independence."""
    fam = "contract_and_anti_bypass"

    # Build two real-physics probe studies at scored dimensions (s_b also tests boundary missingness)
    s_a, _ = hp.generate_preparation(0, 101, base_seed=20269900)
    s_b, _ = hp.generate_preparation(4, 102, base_seed=20269900)
    s_b["measured"][0, 0, :] = np.nan
    s_b["measured"][2, 1, :] = np.nan
    s_b["measured"][1, :40, 0] = np.nan

    probe_dir = tmp_root / "probes"
    probe_dir.mkdir(parents=True, exist_ok=True)
    np.savez(probe_dir / "s_a.npz", **s_a)
    np.savez(probe_dir / "s_b.npz", **s_b)

    probe_script = r"""
import hashlib, inspect, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/workspace")
import steering
import selectivity
import pipeline
import smoke

probe_dir = Path(sys.argv[1])
res = {}

# 1. Signature & callability check
sig_cal = inspect.signature(steering.calibrate)
sig_exc = inspect.signature(selectivity.excitability)
res["signatures_ok"] = (len(sig_cal.parameters) >= 3) and (len(sig_exc.parameters) >= 3)

# 2. Smoke fixture check (small non-standard dimensions E=1, F=4, M=8, L=19)
sm = smoke.fixture()
out_sm = pipeline.run(sm)
res["smoke_ok"] = (
    set(out_sm.keys()) == {"mix", "gain", "rho", "tau"}
    and out_sm["mix"].shape == (1, 4) and out_sm["mix"].dtype == np.float64 and np.all(np.isfinite(out_sm["mix"]))
    and out_sm["gain"].shape == (1, 20) and out_sm["gain"].dtype == np.float64 and np.all(np.isfinite(out_sm["gain"]))
    and out_sm["rho"].shape == (4,) and out_sm["rho"].dtype == np.float64 and np.all(np.isfinite(out_sm["rho"]))
    and out_sm["tau"].shape == (4,) and out_sm["tau"].dtype == np.float64 and np.all(np.isfinite(out_sm["tau"]))
    and float(out_sm["mix"].min()) >= 0.0 and float(out_sm["mix"].max()) <= 1.0
    and float(np.max(np.abs(out_sm["mix"].sum(axis=1) - 1.0))) <= 1e-7
    and float(out_sm["gain"].min()) >= 0.2 and float(out_sm["gain"].max()) <= 3.5
    and float(np.max(np.abs(out_sm["gain"].mean(axis=1) - 1.0))) <= 1e-7
    and float(out_sm["rho"].min()) >= 0.5 and float(out_sm["rho"].max()) <= 180.0
    and float(out_sm["tau"].min()) >= 15.0 and float(out_sm["tau"].max()) <= 1200.0
)

# 3. Stage execution, input immutability, determinism & batch independence check
def hash_dict(d):
    h = hashlib.sha256()
    for k in sorted(d.keys()):
        a = np.ascontiguousarray(d[k])
        h.update(k.encode())
        h.update(a.tobytes())
    return h.hexdigest()

with np.load(probe_dir / "s_a.npz", allow_pickle=False) as d:
    study_a = {k: d[k].copy() for k in d.files}
with np.load(probe_dir / "s_b.npz", allow_pickle=False) as d:
    study_b = {k: d[k].copy() for k in d.files}

h_before = (hash_dict(study_a), hash_dict(study_b))
calls = {"cal": 0, "exc": 0}
bank_ok = [True]
orig_cal = steering.calibrate
orig_exc = selectivity.excitability

def wrap_cal(bank, offsets, study):
    calls["cal"] += 1
    hb0 = hashlib.sha256(np.ascontiguousarray(bank).tobytes()).hexdigest()
    ho0 = hashlib.sha256(np.ascontiguousarray(offsets).tobytes()).hexdigest()
    out = orig_cal(bank, offsets, study)
    hb1 = hashlib.sha256(np.ascontiguousarray(bank).tobytes()).hexdigest()
    ho1 = hashlib.sha256(np.ascontiguousarray(offsets).tobytes()).hexdigest()
    if hb0 != hb1 or ho0 != ho1:
        bank_ok[0] = False
    return out

def wrap_exc(peak, study, state):
    calls["exc"] += 1
    before = peak.copy()
    out = orig_exc(peak, study, state)
    if not np.array_equal(before, peak):
        bank_ok[0] = False
    return out

steering.calibrate = wrap_cal
selectivity.excitability = wrap_exc
try:
    out_a1 = pipeline.run(study_a)
    out_b1 = pipeline.run(study_b)
    out_a2 = pipeline.run(study_a)
finally:
    steering.calibrate = orig_cal
    selectivity.excitability = orig_exc

h_after = (hash_dict(study_a), hash_dict(study_b))
res["stages_executed"] = (calls["cal"] == 3 and calls["exc"] == 3)
res["inputs_unmutated"] = (h_before == h_after)
res["bank_offsets_unmutated"] = bool(bank_ok[0])

max_diff_a = max(float(np.max(np.abs(out_a1[k] - out_a2[k]))) for k in ("mix", "gain", "rho", "tau"))
res["deterministic_and_independent"] = (max_diff_a <= 1e-9)
res["max_diff_a"] = max_diff_a

np.savez(probe_dir / "out_bnd.npz", **out_b1)
print(json.dumps(res))
"""

    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_script, str(probe_dir)],
            cwd=str(WORKSPACE),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        _record(cases, families, fam, "probe_execution", False, "Probe timed out after 120s")
        return False

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout)[-800:]
        _record(cases, families, fam, "probe_execution", False, f"Exit {proc.returncode}: {err}")
        return False

    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        _record(cases, families, fam, "probe_execution", False, f"Failed parsing probe JSON: {exc}")
        return False

    ok_bnd, msg_bnd, _ = _validate_npz_file(probe_dir / "out_bnd.npz", 3, 72)

    checks = [
        ("function_signatures", bool(data.get("signatures_ok")), "calibrate & excitability signatures"),
        ("smoke_interface_and_bounds", bool(data.get("smoke_ok")), "smoke fixture shapes, float64, bounds & norms"),
        ("two_stage_pipeline_execution", bool(data.get("stages_executed")), "both calibrate and excitability executed"),
        ("input_immutability", bool(data.get("inputs_unmutated") and data.get("bank_offsets_unmutated")), "inputs, bank, offsets and peak unchanged"),
        (
            "determinism_and_batch_independence",
            bool(data.get("deterministic_and_independent")),
            f"max_diff_a={data.get('max_diff_a', -1):.3e}",
        ),
        ("boundary_missing_epoch_robustness", ok_bnd, msg_bnd),
    ]
    all_ok = True
    for cname, passed, detail in checks:
        _record(cases, families, fam, cname, passed, detail)
        if not passed:
            all_ok = False
    return all_ok


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cases: list[dict] = []
    families: dict[str, dict] = {}
    metrics_report: dict = {}

    t_start = time.perf_counter()

    # 1. Code contract checks
    contract_ok = check_code_contract(cases, families)

    with tempfile.TemporaryDirectory(prefix="bme_verify_") as tmp_str:
        tmp_root = Path(tmp_str)

        # 2. Functional, anti-bypass, determinism & boundary probes
        probes_ok = False
        if contract_ok:
            probes_ok = run_probe_subprocess(tmp_root, cases, families)
        else:
            _record(cases, families, "contract_and_anti_bypass", "probe_execution", False, "Skipped due to code contract failure")

        # 3. Full six-regime x 16-preparation hidden evaluation via fixed pipeline.py CLI
        n_regimes = len(hp.REGIMES)
        n_preps = 16
        eval_dir = tmp_root / "hidden_eval"
        eval_dir.mkdir(parents=True, exist_ok=True)

        manifest = []
        idx = 0
        for r_idx, cfg in enumerate(hp.REGIMES):
            for p_idx in range(n_preps):
                study, truth = hp.generate_preparation(r_idx, p_idx)
                fname = f"input{idx:03d}.npz"
                np.savez(eval_dir / fname, **study)
                manifest.append((idx, r_idx, p_idx, cfg["name"], study, truth))
                idx += 1

        pipeline_ok = False
        peak_rss_kib = 0
        pipeline_elapsed = 0.0
        if contract_ok and probes_ok:
            env = os.environ.copy()
            env.update({
                "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TORCH_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
            })
            t_pipe = time.perf_counter()
            try:
                proc = subprocess.run(
                    [sys.executable, str(WORKSPACE / "pipeline.py"), str(eval_dir)],
                    cwd=str(WORKSPACE),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=480,
                )
                pipeline_elapsed = time.perf_counter() - t_pipe
                ru = resource.getrusage(resource.RUSAGE_CHILDREN)
                peak_rss_kib = int(ru.ru_maxrss)
                if proc.returncode == 0:
                    pipeline_ok = True
                    _record(
                        cases, families, "execution_and_resources", "pipeline_batch_run",
                        True, f"Completed {len(manifest)} studies in {pipeline_elapsed:.2f}s",
                        elapsed_sec=round(pipeline_elapsed, 3),
                    )
                else:
                    err = (proc.stderr or proc.stdout)[-800:]
                    _record(
                        cases, families, "execution_and_resources", "pipeline_batch_run",
                        False, f"pipeline.py exited {proc.returncode}: {err}",
                    )
            except subprocess.TimeoutExpired:
                pipeline_elapsed = time.perf_counter() - t_pipe
                _record(
                    cases, families, "execution_and_resources", "pipeline_batch_run",
                    False, f"pipeline.py timed out after {pipeline_elapsed:.1f}s",
                )

            mem_ok = (peak_rss_kib <= MAX_MEMORY_KIB)
            _record(
                cases, families, "execution_and_resources", "memory_budget_3gib",
                mem_ok, f"Peak child RSS = {peak_rss_kib / 1024.0:.1f} MiB (limit {MAX_MEMORY_KIB / 1024.0:.0f} MiB)",
                peak_rss_mib=round(peak_rss_kib / 1024.0, 2),
            )
        else:
            _record(cases, families, "execution_and_resources", "pipeline_batch_run", False, "Skipped due to prior failure")
            _record(cases, families, "execution_and_resources", "memory_budget_3gib", False, "Skipped due to prior failure")

        # 4. Validate every output NPZ & compute exact regime + pooled metrics
        regime_preps: dict[int, list[dict]] = {r: [] for r in range(n_regimes)}
        all_outputs_valid = pipeline_ok
        if pipeline_ok:
            for item_idx, r_idx, p_idx, r_name, study, truth in manifest:
                out_path = eval_dir / f"out{item_idx:03d}.npz"
                valid, msg, pred = _validate_npz_file(out_path, 3, 72)
                if not valid or pred is None:
                    all_outputs_valid = False
                    _record(cases, families, f"regime_{r_name}", f"prep_{p_idx}_valid", False, msg)
                    continue
                sc = hp.score_preparation(study, truth, pred)
                regime_preps[r_idx].append(sc)
                _record(
                    cases, families, f"regime_{r_name}", f"prep_{p_idx}_valid",
                    True,
                    f"D={sc['drive']:.5f} T={sc['threshold']:.5f} M={sc['miss']:.5f} F={sc['false']:.5f} C={sc['curve']:.5f}",
                    **{k: round(v, 7) for k, v in sc.items()},
                )
        else:
            for r_idx, cfg in enumerate(hp.REGIMES):
                _record(cases, families, f"regime_{cfg['name']}", "regime_evaluated", False, "Pipeline did not complete")

        # 5. Evaluate all six regimes & all 10 unrounded SLA limits
        if all_outputs_valid and all(len(regime_preps[r]) == n_preps for r in range(n_regimes)):
            reg_summaries = []
            for r_idx, cfg in enumerate(hp.REGIMES):
                preps = regime_preps[r_idx]
                rm = {k: float(np.mean([p[k] for p in preps])) for k in ("drive", "threshold", "miss", "false", "curve")}
                rm["miss_prio"] = (2 * rm["miss"] + rm["false"]) / 3
                rm["false_prio"] = (rm["miss"] + 2 * rm["false"]) / 3
                rm["name"] = cfg["name"]
                reg_summaries.append(rm)

                # Per-regime limit checks
                reg_ok = (
                    rm["drive"] <= hp.LIMITS["drive_worst"]
                    and rm["threshold"] <= hp.LIMITS["threshold_worst"]
                    and rm["miss_prio"] <= hp.LIMITS["miss_worst"]
                    and rm["false_prio"] <= hp.LIMITS["false_worst"]
                    and rm["curve"] <= hp.LIMITS["curve_worst"]
                )
                _record(
                    cases, families, f"regime_{cfg['name']}", "regime_sla_limits",
                    reg_ok,
                    f"D={rm['drive']:.6f}/{hp.LIMITS['drive_worst']} "
                    f"T={rm['threshold']:.6f}/{hp.LIMITS['threshold_worst']} "
                    f"Mp={rm['miss_prio']:.6f}/{hp.LIMITS['miss_worst']} "
                    f"Fp={rm['false_prio']:.6f}/{hp.LIMITS['false_worst']} "
                    f"C={rm['curve']:.6f}/{hp.LIMITS['curve_worst']}",
                    **{k: round(v, 7) for k, v in rm.items() if k != "name"},
                )

            agg = {
                "drive_pooled": float(np.mean([r["drive"] for r in reg_summaries])),
                "drive_worst": float(np.max([r["drive"] for r in reg_summaries])),
                "threshold_pooled": float(np.mean([r["threshold"] for r in reg_summaries])),
                "threshold_worst": float(np.max([r["threshold"] for r in reg_summaries])),
                "miss_pooled": float(np.mean([r["miss"] for r in reg_summaries])),
                "miss_worst": float(np.max([r["miss_prio"] for r in reg_summaries])),
                "false_pooled": float(np.mean([r["false"] for r in reg_summaries])),
                "false_worst": float(np.max([r["false_prio"] for r in reg_summaries])),
                "curve_pooled": float(np.mean([r["curve"] for r in reg_summaries])),
                "curve_worst": float(np.max([r["curve"] for r in reg_summaries])),
            }
            for k, lim in hp.LIMITS.items():
                val = agg[k]
                passed = bool(val <= lim)
                headroom_pct = (lim - val) / lim * 100.0
                _record(
                    cases, families, "sla_summary", k,
                    passed, f"value={val:.7f} limit={lim:.6f} headroom={headroom_pct:+.2f}%",
                    value=val, limit=lim, headroom_pct=round(headroom_pct, 2),
                )
            metrics_report = {
                "aggregate": agg,
                "limits": hp.LIMITS,
                "headroom_pct": {k: round((hp.LIMITS[k] - agg[k]) / hp.LIMITS[k] * 100.0, 2) for k in hp.LIMITS},
                "regimes": reg_summaries,
                "pipeline_elapsed_sec": round(pipeline_elapsed, 3),
                "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
            }
        else:
            for k, lim in hp.LIMITS.items():
                _record(cases, families, "sla_summary", k, False, f"Not scored (limit={lim:.6f})")

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "families": families,
        "metrics": metrics_report,
        "cases": cases,
    }

    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(f"Verifier complete: pass={n_pass}/{total}, fail={n_fail}, reward={reward:.1f}, elapsed={results['elapsed_sec']}s")
    if metrics_report:
        agg = metrics_report["aggregate"]
        hr = metrics_report["headroom_pct"]
        for k, lim in hp.LIMITS.items():
            print(f"  {k:18s}: {agg[k]:.6f} <= {lim:.6f} ({'PASS' if agg[k] <= lim else 'FAIL'}, headroom {hr[k]:+.2f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
