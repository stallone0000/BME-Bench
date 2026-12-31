"""Independent hidden evaluator for CONTRACT.md across 12 regimes + pooled + integration."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

from synth_regimes import REGIMES, RegimeSpec, generate_edge_cases, generate_regime
from verify_integration import run_all_integration_checks, validate_output_array

LOG_DIR = Path("/logs/verifier")
BATCH_TIMEOUT_SEC = 90.0
TOTAL_BUDGET_SEC = 600.0
MAX_RSS_MIB = 3072.0  # 3 GiB

CEILINGS = {
    "standard": {
        "miss_score": 0.425,
        "artifact_score": 0.185,
        "spike_score": 0.347,
        "boundary": 0.164,
        "source": 0.314,
        "ber": 0.122,
    },
    "stress": {
        "miss_score": 0.425,
        "artifact_score": 0.281,
        "spike_score": 0.519,
        "boundary": 0.199,
        "source": 0.362,
        "ber": 0.122,
    },
    "pooled": {
        "miss_score": 0.282,
        "artifact_score": 0.199,
        "spike_score": 0.355,
        "boundary": 0.154,
        "source": 0.288,
    },
}


def compute_metrics(
    out: np.ndarray,
    is_gen: np.ndarray,
    spike: np.ndarray,
    L: np.ndarray,
    R: np.ndarray,
    u: np.ndarray,
) -> Dict[str, float]:
    G = is_gen
    A = ~is_gen
    p = out[:, 0]
    q = out[:, 1]
    l = out[:, 2]
    r = out[:, 3]
    v = out[:, 4:]

    miss_score = float(np.sqrt(np.mean((1.0 - p[G]) ** 2)))
    artifact_score = float(np.sqrt(np.mean(p[A] ** 2)))
    spike_score = float(np.sqrt(np.mean((q[G] - spike[G]) ** 2)))

    span = (R[G] - L[G]).astype(np.float64)
    bnd = np.minimum(1.0, (np.abs(l[G] - L[G]) + np.abs(r[G] - R[G])) / span)
    boundary = float(np.mean(bnd))

    u_norm = np.linalg.norm(u[G], axis=1)
    diff_norm = np.linalg.norm(v[G] - u[G], axis=1)
    src = np.minimum(1.5, diff_norm / u_norm)
    source = float(np.mean(src))

    miss_rate = float(np.mean(p[G] < 0.5))
    fp_rate = float(np.mean(p[A] >= 0.5))
    ber = float(0.5 * (miss_rate + fp_rate))

    return {
        "miss_score": miss_score,
        "artifact_score": artifact_score,
        "spike_score": spike_score,
        "boundary": boundary,
        "source": source,
        "miss_rate": miss_rate,
        "fp_rate": fp_rate,
        "ber": ber,
    }


def _read_vmhwm_mib(pid: int) -> float:
    try:
        text = Path(f"/proc/{pid}/status").read_text()
        for line in text.splitlines():
            if line.startswith("VmHWM:") or line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    val_kb = float(parts[1])
                    if line.startswith("VmHWM:"):
                        return val_kb / 1024.0
        return 0.0
    except OSError:
        return 0.0


def run_pipeline_batch(batch_dir: Path, timeout_sec: float) -> Tuple[bool, float, float, str]:
    """Run /workspace/pipeline.py in an isolated subprocess with timeout and RSS monitoring."""
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("TORCH_NUM_THREADS", "2")
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    t0 = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "/workspace/pipeline.py", str(batch_dir)],
        cwd="/workspace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    peak_mib = 0.0
    try:
        while proc.poll() is None:
            rss = _read_vmhwm_mib(proc.pid)
            if rss > peak_mib:
                peak_mib = rss
            if (time.monotonic() - t0) > timeout_sec:
                proc.kill()
                proc.communicate()
                return False, time.monotonic() - t0, peak_mib, f"batch timed out after {timeout_sec:.1f}s"
            time.sleep(0.05)
        stdout, stderr = proc.communicate()
    except Exception as exc:
        try:
            proc.kill()
            proc.communicate()
        except Exception:
            pass
        return False, time.monotonic() - t0, peak_mib, f"runner exception: {exc}"

    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        err_tail = (stderr or stdout or "").strip()[-400:]
        return False, elapsed, peak_mib, f"pipeline.py exited {proc.returncode}: {err_tail}"
    if peak_mib > MAX_RSS_MIB:
        return False, elapsed, peak_mib, f"peak RSS {peak_mib:.1f} MiB exceeds {MAX_RSS_MIB:.0f} MiB"
    return True, elapsed, peak_mib, "ok"


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    cases: List[Dict[str, Any]] = []
    regime_summaries: Dict[str, Any] = {}
    pooled_summary: Dict[str, Any] = {}

    # 1. Integration, prefix, anti-bypass, determinism, statelessness
    edge_raw, edge_band = generate_edge_cases()
    integ_cases = run_all_integration_checks(edge_raw, edge_band)
    cases.extend(integ_cases)
    integ_ok = all(c["passed"] for c in integ_cases)

    # 2. Evaluate all 12 hidden regimes (only if fixed files & pipeline are intact; still run if integration fails?
    # Running regimes even when prefix check fails is helpful for diagnostics unless immutable pipeline broke.)
    pooled_out: List[np.ndarray] = []
    pooled_gen: List[np.ndarray] = []
    pooled_spk: List[np.ndarray] = []
    pooled_L: List[np.ndarray] = []
    pooled_R: List[np.ndarray] = []
    pooled_u: List[np.ndarray] = []
    all_batches_produced = True

    with tempfile.TemporaryDirectory(prefix="bme_eval_") as tmp_root:
        tmp_path = Path(tmp_root)
        for spec in REGIMES:
            remaining = TOTAL_BUDGET_SEC - (time.monotonic() - t_start)
            if remaining <= 2.0:
                all_batches_produced = False
                cases.append(
                    {
                        "id": f"regime_{spec.name}",
                        "family": spec.family,
                        "passed": False,
                        "detail": f"total verification budget ({TOTAL_BUDGET_SEC:.0f}s) exhausted before {spec.name}",
                    }
                )
                continue

            t_gen0 = time.monotonic()
            data = generate_regime(spec)
            t_gen = time.monotonic() - t_gen0

            bdir = tmp_path / spec.name
            bdir.mkdir()
            np.savez(bdir / "input.npz", raw=data["raw"], band=data["band"])

            b_timeout = min(BATCH_TIMEOUT_SEC, max(5.0, TOTAL_BUDGET_SEC - (time.monotonic() - t_start)))
            ok_run, elapsed, peak_mib, msg_run = run_pipeline_batch(bdir, b_timeout)
            res_path = bdir / "result.npy"

            if not ok_run or not res_path.is_file():
                all_batches_produced = False
                detail = msg_run if not ok_run else "result.npy not produced"
                cases.append(
                    {
                        "id": f"regime_{spec.name}",
                        "family": spec.family,
                        "passed": False,
                        "detail": detail,
                        "runtime_sec": round(elapsed, 3),
                        "peak_rss_mib": round(peak_mib, 1),
                    }
                )
                regime_summaries[spec.name] = {"group": spec.group, "passed": False, "error": detail}
                continue

            try:
                out = np.load(res_path, allow_pickle=False)
            except Exception as exc:
                all_batches_produced = False
                detail = f"failed loading result.npy (non-pickle): {exc}"
                cases.append(
                    {
                        "id": f"regime_{spec.name}",
                        "family": spec.family,
                        "passed": False,
                        "detail": detail,
                    }
                )
                regime_summaries[spec.name] = {"group": spec.group, "passed": False, "error": detail}
                continue

            ok_arr, msg_arr = validate_output_array(out, len(data["raw"]))
            if not ok_arr:
                all_batches_produced = False
                cases.append(
                    {
                        "id": f"regime_{spec.name}",
                        "family": spec.family,
                        "passed": False,
                        "detail": f"output contract violation: {msg_arr}",
                    }
                )
                regime_summaries[spec.name] = {"group": spec.group, "passed": False, "error": msg_arr}
                continue

            metrics = compute_metrics(out, data["is_genuine"], data["spike"], data["L"], data["R"], data["u"])
            limits = CEILINGS[spec.group]
            failed_axes = [
                f"{k}={metrics[k]:.4f}>{limits[k]:.3f}"
                for k, lim in limits.items()
                if metrics[k] > lim
            ]
            passed_regime = len(failed_axes) == 0

            cases.append(
                {
                    "id": f"regime_{spec.name}",
                    "family": spec.family,
                    "group": spec.group,
                    "n_rows": int(len(data["raw"])),
                    "passed": passed_regime,
                    "metrics": {k: round(v, 6) for k, v in metrics.items()},
                    "ceilings": limits,
                    "failed_axes": failed_axes,
                    "gen_sec": round(t_gen, 3),
                    "runtime_sec": round(elapsed, 3),
                    "peak_rss_mib": round(peak_mib, 1),
                    "detail": "all SLA metrics within ceiling" if passed_regime else "; ".join(failed_axes),
                }
            )
            regime_summaries[spec.name] = {
                "group": spec.group,
                "family": spec.family,
                "n_rows": int(len(data["raw"])),
                "passed": passed_regime,
                "metrics": metrics,
                "failed_axes": failed_axes,
                "runtime_sec": round(elapsed, 3),
                "peak_rss_mib": round(peak_mib, 1),
            }

            pooled_out.append(out)
            pooled_gen.append(data["is_genuine"])
            pooled_spk.append(data["spike"])
            pooled_L.append(data["L"])
            pooled_R.append(data["R"])
            pooled_u.append(data["u"])

    # 3. Pooled aggregate SLA across all 12 regimes
    if all_batches_produced and len(pooled_out) == len(REGIMES):
        p_metrics = compute_metrics(
            np.concatenate(pooled_out, axis=0),
            np.concatenate(pooled_gen, axis=0),
            np.concatenate(pooled_spk, axis=0),
            np.concatenate(pooled_L, axis=0),
            np.concatenate(pooled_R, axis=0),
            np.concatenate(pooled_u, axis=0),
        )
        p_limits = CEILINGS["pooled"]
        p_failed = [
            f"{k}={p_metrics[k]:.4f}>{p_limits[k]:.3f}"
            for k, lim in p_limits.items()
            if p_metrics[k] > lim
        ]
        p_passed = len(p_failed) == 0
        pooled_summary = {
            "passed": p_passed,
            "metrics": p_metrics,
            "ceilings": p_limits,
            "failed_axes": p_failed,
        }
        cases.append(
            {
                "id": "pooled_all_12_regimes",
                "family": "pooled_aggregate_sla",
                "passed": p_passed,
                "metrics": {k: round(v, 6) for k, v in p_metrics.items()},
                "ceilings": p_limits,
                "failed_axes": p_failed,
                "detail": "all pooled metrics within ceiling" if p_passed else "; ".join(p_failed),
            }
        )
    else:
        cases.append(
            {
                "id": "pooled_all_12_regimes",
                "family": "pooled_aggregate_sla",
                "passed": False,
                "detail": "skipped pooled evaluation because one or more regimes failed execution",
            }
        )

    total_elapsed = time.monotonic() - t_start
    budget_ok = total_elapsed <= TOTAL_BUDGET_SEC
    cases.append(
        {
            "id": "total_time_budget",
            "family": "integration_and_contract",
            "passed": budget_ok,
            "detail": f"total elapsed {total_elapsed:.2f}s <= {TOTAL_BUDGET_SEC:.0f}s",
        }
    )

    # Summarize by family
    families: Dict[str, Dict[str, int]] = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total_n = len(cases)
    pass_n = sum(1 for c in cases if c["passed"])
    fail_n = total_n - pass_n
    reward = 1.0 if (fail_n == 0 and total_n > 0) else 0.0

    results = {
        "counts": {"total": total_n, "pass": pass_n, "fail": fail_n},
        "reward": reward,
        "total_elapsed_sec": round(total_elapsed, 3),
        "families": families,
        "pooled": pooled_summary,
        "regimes": regime_summaries,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")

    print(
        f"VERIFIER DONE: pass={pass_n}/{total_n} fail={fail_n} reward={reward:.1f} elapsed={total_elapsed:.2f}s"
    )
    if pooled_summary:
        pm = pooled_summary["metrics"]
        print(
            f"POOLED: miss={pm['miss_score']:.4f} art={pm['artifact_score']:.4f} "
            f"spk={pm['spike_score']:.4f} bnd={pm['boundary']:.4f} src={pm['source']:.4f} "
            f"ber={pm['ber']:.4f}"
        )
    for c in cases:
        if not c["passed"]:
            print(f"  FAIL [{c['family']}] {c['id']}: {c['detail']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
