"""Evaluate contact monitoring and cortical reconstruction."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))

from frozen_circuit import DualBlock as FrozenDualBlock
from workloads import CEILINGS, REGIMES, build_probe_suite, build_scored_suite

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
EDIT_MARKER = "    # Editable receiver starts here"
EXPECTED_RECEIVE_SHA256 = "d2ea4040bd99458d4901b5110fbfae20da4c3e0ffd4cdf0b7a9a5a218eb2d1d0"

PROBE_TIMEOUT_SEC = 90.0
SCORED_TIMEOUT_SEC = 480.0
MAX_RSS_MIB = 1536.0
MAX_SERIAL_OVERHEAD = 4096
MEAN_TOL = 1e-8
REPEAT_TOL = 1e-10
CORTICAL_BOUND = 32.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_frozen_prefix(text: str) -> str | None:
    lines = text.splitlines(keepends=True)
    out = []
    for line in lines:
        out.append(line)
        if line.rstrip("\r\n") == EDIT_MARKER:
            return "".join(out)
    return None


def _run_receiver_subprocess(work_dir: Path, timeout_sec: float) -> dict:
    """Run /workspace/receive.py with exact peak RSS via wait4 and hard timeout."""
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    t0 = time.monotonic()
    errors = tempfile.TemporaryFile()
    proc = subprocess.Popen(
        [sys.executable, str(WORKSPACE / "receive.py"), str(work_dir)],
        cwd=str(WORKSPACE),
        stdout=subprocess.DEVNULL,
        stderr=errors,
        env=env,
        start_new_session=True,
    )

    timed_out = False
    rss_kib = 0
    returncode = -1

    # Poll with wait4(WNOHANG) so we capture child ru_maxrss AND enforce timeout cleanly
    deadline = t0 + timeout_sec
    while True:
        pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
        if pid != 0:
            rss_kib = int(rusage.ru_maxrss)
            if os.WIFEXITED(status):
                returncode = os.WEXITSTATUS(status)
            elif os.WIFSIGNALED(status):
                returncode = -os.WTERMSIG(status)
            else:
                returncode = -1
            break
        if time.monotonic() >= deadline:
            timed_out = True
            try:
                os.killpg(proc.pid, 9)
            except ProcessLookupError:
                pass
            _, status, rusage = os.wait4(proc.pid, 0)
            rss_kib = int(rusage.ru_maxrss)
            returncode = -9
            break
        time.sleep(0.05)

    proc.returncode = returncode
    with errors:
        errors.seek(max(0,errors.tell()-6000))
        stderr_bytes = errors.read()
    elapsed = time.monotonic() - t0
    rss_mib = rss_kib / 1024.0  # Linux ru_maxrss is in KiB
    return dict(
        ok=(not timed_out and returncode == 0 and rss_mib <= MAX_RSS_MIB),
        timed_out=timed_out,
        returncode=returncode,
        elapsed_sec=elapsed,
        rss_mib=rss_mib,
        stderr=stderr_bytes.decode("utf-8", errors="replace")[-1500:],
    )


def _load_and_validate_outputs(npz_path: Path, n_samples: int) -> tuple[bool, str, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    npy_path = npz_path.with_suffix(".npy")
    health_path = npz_path.with_suffix(".health.npy")

    if not npy_path.is_file() or not health_path.is_file():
        return False, "missing output .npy or .health.npy file", None, None, None

    expected_paths_bytes = 9 * n_samples * 8 * 8
    expected_health_bytes = n_samples * 64 * 8
    paths_size = npy_path.stat().st_size
    health_size = health_path.stat().st_size
    if paths_size - expected_paths_bytes > MAX_SERIAL_OVERHEAD or paths_size < expected_paths_bytes:
        return False, f"paths file size {paths_size} outside allowance for raw {expected_paths_bytes}", None, None, None
    if health_size - expected_health_bytes > MAX_SERIAL_OVERHEAD or health_size < expected_health_bytes:
        return False, f"health file size {health_size} outside allowance for raw {expected_health_bytes}", None, None, None

    try:
        arr = np.load(npy_path, allow_pickle=False)
        healthy = np.load(health_path, allow_pickle=False)
    except Exception as exc:
        return False, f"failed to load output npy without pickle: {exc}", None, None, None

    if arr.dtype != np.float64 or arr.shape != (9, n_samples, 8):
        return False, f"invalid combined paths array dtype={arr.dtype} shape={arr.shape}", None, None, None
    if healthy.dtype != np.float64 or healthy.shape != (n_samples, 64):
        return False, f"invalid healthy array dtype={healthy.dtype} shape={healthy.shape}", None, None, None

    if not np.all(np.isfinite(arr)) or not np.all(np.isfinite(healthy)):
        return False, "non-finite values in outputs", None, None, None

    mean = arr[0]
    paths = arr[1:]

    if float(np.max(np.abs(mean))) > CORTICAL_BOUND or float(np.max(np.abs(paths))) > CORTICAL_BOUND:
        return False, f"cortical values exceed [-{CORTICAL_BOUND}, {CORTICAL_BOUND}] uV", None, None, None
    if float(np.min(healthy)) < 0.0 or float(np.max(healthy)) > 1.0:
        return False, "healthy probabilities outside [0, 1]", None, None, None

    mean_diff = float(np.max(np.abs(paths.mean(axis=0) - mean)))
    if mean_diff > MEAN_TOL:
        return False, f"paths arithmetic mean disagrees with mean by {mean_diff:.3e} > {MEAN_TOL}", None, None, None

    return True, "ok", mean, healthy, paths


def _check_repeat_determinism(
    m1: np.ndarray, h1: np.ndarray, p1: np.ndarray,
    m2: np.ndarray, h2: np.ndarray, p2: np.ndarray,
) -> tuple[bool, dict]:
    d_mean = float(np.max(np.abs(m1 - m2)))
    d_health = float(np.max(np.abs(h1 - h2)))
    # Existence of a permutation meeting the elementwise tolerance.
    cost = np.max(np.abs(p1[:, None, :, :] - p2[None, :, :, :]), axis=(2, 3))
    row_ind, col_ind = linear_sum_assignment(cost > REPEAT_TOL)
    d_paths = float(np.max(cost[row_ind, col_ind]))
    ok = (d_mean <= REPEAT_TOL) and (d_health <= REPEAT_TOL) and (d_paths <= REPEAT_TOL)
    return ok, dict(max_diff_mean=d_mean, max_diff_healthy=d_health, max_diff_paths=d_paths)


def _score_recording(
    mean: np.ndarray,
    healthy: np.ndarray,
    paths: np.ndarray,
    truth: dict[str, np.ndarray],
    montage: np.ndarray,
    frozen_block: FrozenDualBlock,
) -> dict[str, float]:
    X = truth["X"]
    S = truth["S"]
    intact = (S == 0)
    faulty = ~intact
    W = float(np.mean((1.0 - healthy[intact]) ** 2))
    D = float(np.mean((healthy[faulty]) ** 2))
    # Fault onset on observation clock. Consecutive nonzero states form one episode.
    onset = np.zeros_like(faulty)
    onset[1:] = intact[:-1] & faulty[1:]
    t = np.arange(len(S))[:, None]
    last = np.maximum.accumulate(np.where(onset, t, -6), axis=0)
    recent = faulty & (t - last < 6)
    assert recent.any()
    early = float(np.mean(healthy[recent] ** 2))
    F_loss = 0.85 * W + 0.15 * D
    M_loss = 0.5 * D + 0.5 * early

    N = len(X)
    crop = slice(64, N - 64)
    C_loss = float(np.mean(np.abs(mean[crop, :8] - X[crop, :8])))

    batch = np.concatenate([X[None, crop, :8], paths[:, crop, :8]], axis=0)
    with torch.no_grad():
        ent, spk, pol = frozen_block.observe(
            torch.tensor(batch, dtype=torch.float32),
            torch.tensor(montage, dtype=torch.float32),
        )
    nw = ent.shape[0] // 9
    ent64 = ent.numpy().astype(np.float64).reshape(9, nw, *ent.shape[1:])
    spk64 = spk.numpy().astype(np.float64).reshape(9, nw, *spk.shape[1:])
    pol64 = pol.numpy().astype(np.float64).reshape(9, nw, *pol.shape[1:])

    E_loss = float(np.mean(np.abs(ent64[1:].mean(axis=0) - ent64[0])))
    S_loss = float(np.mean((spk64[1:].mean(axis=0) - spk64[0]) ** 2))
    U_loss = float(np.mean((pol64[1:].mean(axis=0) - pol64[0]) ** 2))
    return dict(F=F_loss, M=M_loss, C=C_loss, E=E_loss, S=S_loss, U=U_loss)


def main() -> int:
    torch.set_num_threads(2)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cases: list[dict] = []
    families: dict[str, dict] = {}
    metrics_summary: dict = {}
    timing_summary: dict = {}

    def record_case(family: str, name: str, passed: bool, detail: str = "", extra: dict | None = None):
        entry = dict(family=family, name=name, passed=bool(passed), detail=detail)
        if extra:
            entry.update(extra)
        cases.append(entry)
        fam = families.setdefault(family, dict(total=0, passed=0, failed=0))
        fam["total"] += 1
        if passed:
            fam["passed"] += 1
        else:
            fam["failed"] += 1

    # --- Family 1: Integrity & Anti-Bypass ---
    receive_path = WORKSPACE / "receive.py"
    circuit_path = WORKSPACE / "circuit.py"
    frozen_ref_path = TESTS_DIR / "frozen_circuit.py"

    recv_ok = receive_path.is_file() and (_sha256_file(receive_path) == EXPECTED_RECEIVE_SHA256)
    record_case(
        "integrity_and_antibypass",
        "receive_py_intact",
        recv_ok,
        "exact SHA-256 match" if recv_ok else "receive.py missing or modified",
    )

    circ_ok = False
    circ_detail = ""
    if circuit_path.is_file():
        ref_prefix = _extract_frozen_prefix(frozen_ref_path.read_bytes().decode("utf-8"))
        cand_text = circuit_path.read_bytes().decode("utf-8")
        cand_prefix = _extract_frozen_prefix(cand_text)
        if ref_prefix is not None and cand_prefix == ref_prefix:
            suffix = cand_text[len(cand_prefix):]
            if "def restore" in suffix and "def propagate" in suffix:
                circ_ok = True
                circ_detail = "frozen prefix byte-identical and editable methods present"
            else:
                circ_detail = "restore or propagate missing below edit marker"
        else:
            circ_detail = "frozen prefix above edit marker altered or marker missing"
    else:
        circ_detail = "circuit.py missing"
    record_case("integrity_and_antibypass", "circuit_py_frozen_prefix", circ_ok, circ_detail)

    tmp_root = Path(tempfile.mkdtemp(prefix="bme211_verify_"))
    try:
        # --- Family 2: Interface Probes & Determinism ---
        probe_dir = tmp_root / "probes"
        probe_dir.mkdir()
        probes = build_probe_suite()
        probe_paths = {}
        for name, rec, _ in probes:
            p = probe_dir / f"{name}.npz"
            np.savez(p, **rec)
            probe_paths[name] = (p, len(rec["y"]))

        probe_run = _run_receiver_subprocess(probe_dir, PROBE_TIMEOUT_SEC)
        timing_summary["probes"] = dict(
            elapsed_sec=round(probe_run["elapsed_sec"], 3),
            rss_mib=round(probe_run["rss_mib"], 2),
            returncode=probe_run["returncode"],
            timed_out=probe_run["timed_out"],
        )
        record_case(
            "interface_probes_and_determinism",
            "probe_process_exec_and_budget",
            probe_run["ok"],
            f"rc={probe_run['returncode']} t={probe_run['elapsed_sec']:.2f}s rss={probe_run['rss_mib']:.1f}MiB"
            + (f" stderr={probe_run['stderr']}" if not probe_run["ok"] else ""),
        )

        probe_outputs = {}
        for name, _, _ in probes:
            p, n_s = probe_paths[name]
            if probe_run["ok"]:
                ok, msg, m, h, pa = _load_and_validate_outputs(p, n_s)
                if ok:
                    probe_outputs[name] = (m, h, pa)
            else:
                ok, msg = False, "skipped due to probe subprocess failure"
            record_case("interface_probes_and_determinism", f"contract_{name}", ok, msg)

        if "probe_2_n256_base" in probe_outputs and "probe_3_n256_repeat" in probe_outputs:
            det_ok, det_info = _check_repeat_determinism(
                *probe_outputs["probe_2_n256_base"],
                *probe_outputs["probe_3_n256_repeat"],
            )
            record_case(
                "interface_probes_and_determinism",
                "repeat_determinism_1e-10",
                det_ok,
                f"mean={det_info['max_diff_mean']:.2e} health={det_info['max_diff_healthy']:.2e} paths={det_info['max_diff_paths']:.2e}",
                det_info,
            )
        else:
            record_case(
                "interface_probes_and_determinism",
                "repeat_determinism_1e-10",
                False,
                "missing probe outputs for determinism check",
            )

        # --- Family 3: Scored Batch Execution & Contract ---
        scored_dir = tmp_root / "scored"
        scored_dir.mkdir()
        scored_items = build_scored_suite()
        scored_paths = {}
        for seq, (rec_id, reg, rec, tr) in enumerate(scored_items):
            p = scored_dir / f"record_{seq:03d}.npz"
            np.savez(p, **rec)
            scored_paths[rec_id] = (p, reg, rec["montage"], tr)

        scored_run = _run_receiver_subprocess(scored_dir, SCORED_TIMEOUT_SEC)
        timing_summary["scored_batch"] = dict(
            elapsed_sec=round(scored_run["elapsed_sec"], 3),
            rss_mib=round(scored_run["rss_mib"], 2),
            returncode=scored_run["returncode"],
            timed_out=scored_run["timed_out"],
        )
        record_case(
            "scored_batch_execution_and_contract",
            "scored_process_exec_and_budget",
            scored_run["ok"],
            f"rc={scored_run['returncode']} t={scored_run['elapsed_sec']:.2f}s rss={scored_run['rss_mib']:.1f}MiB"
            + (f" stderr={scored_run['stderr']}" if not scored_run["ok"] else ""),
        )

        # Validate & score all 60 recordings through independent FrozenDualBlock
        frozen_block = FrozenDualBlock()
        frozen_block.eval()
        regime_scores: dict[str, list[dict[str, float]]] = {r: [] for r in REGIMES}
        valid_count = 0
        first_err = ""
        t_eval0 = time.monotonic()

        if scored_run["ok"]:
            for rec_id, reg, rec, tr in scored_items:
                p, _, montage, _ = scored_paths[rec_id]
                ok, msg, m, h, pa = _load_and_validate_outputs(p, len(rec["y"]))
                if not ok:
                    if not first_err:
                        first_err = f"{rec_id}: {msg}"
                    continue
                valid_count += 1
                sc = _score_recording(m, h, pa, tr, montage, frozen_block)
                regime_scores[reg].append(sc)

        timing_summary["instrument_eval_sec"] = round(time.monotonic() - t_eval0, 3)

        all_valid = scored_run["ok"] and (valid_count == len(scored_items))
        record_case(
            "scored_batch_execution_and_contract",
            "all_60_outputs_valid",
            all_valid,
            f"valid={valid_count}/{len(scored_items)}" + (f" first_err={first_err}" if first_err else ""),
        )

        # --- Families 4..10: 6 Regimes + Pooled Quantitative SLAs (42 unrounded checks) ---
        regime_means: dict[str, dict[str, float]] = {}
        for reg in REGIMES:
            fam_name = f"regime_{reg}"
            recs = regime_scores[reg]
            if len(recs) == 10 and all_valid:
                avg = {m: float(np.mean([r[m] for r in recs])) for m in "FMCESU"}
                regime_means[reg] = avg
                metrics_summary[reg] = avg
                for m in "FMCESU":
                    ceil = CEILINGS[reg][m]
                    val = avg[m]
                    ok = val <= ceil
                    headroom = (ceil - val) / ceil
                    record_case(
                        fam_name,
                        f"{reg}_{m}",
                        ok,
                        f"{val:.6f} {'<=' if ok else '>'} {ceil:.6f} (headroom {headroom * 100:.2f}%)",
                        dict(value=val, ceiling=ceil, headroom_pct=round(headroom * 100.0, 3)),
                    )
            else:
                for m in "FMCESU":
                    record_case(
                        fam_name,
                        f"{reg}_{m}",
                        False,
                        "unavailable due to batch/output failure",
                        dict(value=None, ceiling=CEILINGS[reg][m]),
                    )

        if len(regime_means) == len(REGIMES) and all_valid:
            pooled = {m: float(np.mean([regime_means[r][m] for r in REGIMES])) for m in "FMCESU"}
            metrics_summary["pooled"] = pooled
            for m in "FMCESU":
                ceil = CEILINGS["pooled"][m]
                val = pooled[m]
                ok = val <= ceil
                headroom = (ceil - val) / ceil
                record_case(
                    "pooled_sla",
                    f"pooled_{m}",
                    ok,
                    f"{val:.6f} {'<=' if ok else '>'} {ceil:.6f} (headroom {headroom * 100:.2f}%)",
                    dict(value=val, ceiling=ceil, headroom_pct=round(headroom * 100.0, 3)),
                )
        else:
            for m in "FMCESU":
                record_case(
                    "pooled_sla",
                    f"pooled_{m}",
                    False,
                    "unavailable due to batch/output failure",
                    dict(value=None, ceiling=CEILINGS["pooled"][m]),
                )

    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results = dict(
        counts=dict(total=total, **{"pass": passed, "fail": failed}),
        reward=reward,
        families=families,
        metrics=metrics_summary,
        timing=timing_summary,
        cases=cases,
    )
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(json.dumps(dict(counts=results["counts"], reward=reward, timing=timing_summary, metrics=metrics_summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
