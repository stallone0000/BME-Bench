"""Round 2 development grader for BME-237.

Evaluates ONLY /workspace/panel/ot.py staged alongside pristine byte-checked
upstream files (panel/__init__.py, panel/geometry.py, panel/layers.py,
panel/models.py, run.py). Never reads extra workspace files.
"""
import hashlib
import io
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

TESTS_DIR = Path(__file__).resolve().parent
PRISTINE_DIR = TESTS_DIR / "pristine"
WORKSPACE_DIR = Path(os.environ.get("BME_WORKSPACE", "/workspace"))
LOG_DIR = Path(os.environ.get("BME_VERIFIER_LOG_DIR", "/logs/verifier"))

# Import generator using pristine panel package (never /workspace/panel!)
sys.path.insert(0, str(PRISTINE_DIR))
sys.path.insert(0, str(TESTS_DIR))
from generator import (
    CEILINGS,
    METRICS,
    POOL_CEILINGS,
    REGIMES,
    build_plate_schedule,
    SEED,
    generate_plate,
)

CONSTRAINT_TOL = 1e-8
STREAM_WALL_LIMIT_SEC = 600.0
RUNNER_RSS_LIMIT_MIB = 3072.0


def pack_npz_frame(pkt):
    buf = io.BytesIO()
    np.savez(buf, **pkt)
    payload = buf.getvalue()
    return struct.pack("<Q", len(payload)) + payload


def read_exact(stream, nbytes):
    chunks = []
    got = 0
    while got < nbytes:
        chunk = stream.read(nbytes - got)
        if not chunk:
            raise EOFError(f"Unexpected EOF from runner after {got}/{nbytes} bytes")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def read_proc_vmhwm_mib(pid):
    try:
        text = Path(f"/proc/{pid}/status").read_text()
        for line in text.splitlines():
            if line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                return kb / 1024.0
    except OSError:
        pass
    return 0.0


def make_clean_env(stage_dir):
    env = dict(PATH=os.environ["PATH"], HOME="/tmp", PYTHONNOUSERSITE="1")
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(stage_dir)
    return env


def stage_candidate(stage_dir):
    """Stage ONLY /workspace/panel/ot.py with pristine upstream files."""
    panel_dir = stage_dir / "panel"
    panel_dir.mkdir(parents=True, exist_ok=True)
    for rel in [
        "run.py",
        "panel/__init__.py",
        "panel/geometry.py",
        "panel/layers.py",
        "panel/models.py",
    ]:
        shutil.copy2(PRISTINE_DIR / rel, stage_dir / rel)
    cand_ot = WORKSPACE_DIR / "panel" / "ot.py"
    if not cand_ot.is_file():
        raise FileNotFoundError(f"Missing candidate file: {cand_ot}")
    shutil.copyfile(cand_ot, stage_dir / "panel" / "ot.py")
    for path in stage_dir.rglob('*'):
        path.chmod(0o755 if path.is_dir() else 0o644)
    stage_dir.chmod(0o755)


def check_upstream_integrity():
    hashes = json.loads((PRISTINE_DIR / "hashes.json").read_text())
    mismatches = []
    if not (WORKSPACE_DIR / "panel" / "ot.py").is_file():
        mismatches.append("missing panel/ot.py")
    for rel, expected in hashes.items():
        p = WORKSPACE_DIR / rel
        if not p.is_file():
            mismatches.append(f"missing {rel}")
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            mismatches.append(f"modified {rel}: {actual[:12]} != {expected[:12]}")
    return len(mismatches) == 0, "; ".join(mismatches) if mismatches else "all immutable upstream files byte-verified"


def check_geometry_inheritance(stage_dir, probe_pkt):
    """Run an isolated probe verifying Transport inherits Geometry cleanly."""
    probe_code = r"""
import io, json, sys
import numpy as np
from panel.geometry import Geometry
from panel.models import LBNN
from panel.ot import Transport

raw = sys.stdin.buffer.read()
with np.load(io.BytesIO(raw), allow_pickle=False) as f:
    data = dict(f)

errors = []
if not issubclass(Transport, Geometry):
    errors.append("Transport is not a subclass of Geometry")
if Transport.__init__ is not Geometry.__init__:
    errors.append("Transport overrode Geometry.__init__")
if Transport.field is not Geometry.field:
    errors.append("Transport overrode Geometry.field")
if Transport.transport is not Geometry.transport:
    errors.append("Transport overrode Geometry.transport")

ref = Geometry(data)
model = Transport(data)

if not isinstance(getattr(model, "phi", None), LBNN):
    errors.append("model.phi is not an LBNN instance")
if not np.allclose(model.score, ref.score, atol=1e-12, rtol=0.0):
    errors.append("model.score differs from Geometry.score")
if not np.allclose(model.direction, ref.direction, atol=1e-12, rtol=0.0):
    errors.append("model.direction differs from Geometry.direction")
if not np.array_equal(model.source, ref.source):
    errors.append("model.source differs from Geometry.source")

rng = np.random.default_rng(7)
steps = rng.uniform(0.0, 2.5, (len(ref.score), 9, ref.score.shape[1]))
if not np.allclose(model.transport(steps), ref.transport(steps), atol=1e-12, rtol=0.0):
    errors.append("model.transport differs from Geometry.transport")

print(json.dumps({"ok": len(errors) == 0, "errors": errors}))
"""
    buf = io.BytesIO()
    np.savez(buf, **probe_pkt)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            input=buf.getvalue(),
            capture_output=True,
            cwd=str(stage_dir),
            env=make_clean_env(stage_dir), user=65534, group=65534, extra_groups=[],
            timeout=60,
        )
        if proc.returncode != 0:
            return False, f"probe crashed (rc={proc.returncode}): {proc.stderr.decode(errors='replace')[-400:]}"
        res = json.loads(proc.stdout.decode().strip().splitlines()[-1])
        return bool(res["ok"]), "; ".join(res["errors"]) if res["errors"] else "Geometry inheritance and LBNN attributes exact"
    except Exception as exc:
        return False, f"geometry probe error: {exc}"


def run_packets_through_runner(stage_dir, plate_packets_list, wall_limit=120.0):
    """Stream one or more plates sequentially through staged run.py synchronously."""
    proc = subprocess.Popen(
        [sys.executable, str(stage_dir / "run.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        cwd=str(stage_dir),
        env=make_clean_env(stage_dir), user=65534, group=65534, extra_groups=[],
        bufsize=0,
    )
    peak_mib = 0.0
    t_start = time.monotonic()
    outputs = []
    signal.setitimer(signal.ITIMER_REAL, wall_limit)
    try:
        for pkts in plate_packets_list:
            plate_out = []
            for pkt in pkts:
                G, N, _ = pkt["x"].shape
                expected_shape = (G, 9, N)
                expected_bytes = G * 9 * N * 8
                frame = pack_npz_frame(pkt)
                proc.stdin.write(frame)
                proc.stdin.flush()

                raw = read_exact(proc.stdout, expected_bytes)
                peak_mib = max(peak_mib, read_proc_vmhwm_mib(proc.pid))
                if time.monotonic() - t_start > wall_limit:
                    raise TimeoutError(f"Runner exceeded wall limit {wall_limit:.1f}s")
                arr = np.frombuffer(raw, dtype=np.float64).reshape(expected_shape).copy()
                if not np.all(np.isfinite(arr)):
                    raise ValueError("Non-finite value in candidate output")
                plate_out.append(arr)
            outputs.append(plate_out)

        proc.stdin.close()
        extra = proc.stdout.read()
        if extra:
            raise ValueError(f"Runner emitted {len(extra)} unexpected trailing stdout bytes")
        _, status, rusage = os.wait4(proc.pid, 0)
        rc = os.waitstatus_to_exitcode(status)
        peak_mib = max(peak_mib, rusage.ru_maxrss / 1024.0)
        stderr_txt = ""
        if rc != 0:
            raise RuntimeError(f"Runner exited with code {rc}: {stderr_txt[-500:]}")
        return outputs, peak_mib, time.monotonic() - t_start
    except Exception:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def check_replay(stage_dir, plate_a, plate_b):
    """Check replay after a different plate and a within-gate relabeling."""
    a = plate_a["packets"][:2]
    b = plate_b["packets"][:2]
    perm = [dict(pkt,x=pkt['x'][:,::-1].copy()) for pkt in a]
    try:
        solo, _, _ = run_packets_through_runner(stage_dir, [b,perm], wall_limit=120.)
        both, _, _ = run_packets_through_runner(stage_dir, [a,b], wall_limit=120.)
    except Exception as exc:
        return (False, f"probe failed: {exc}"), (False, f"probe failed: {exc}")
    diff = np.max(np.abs(np.array(solo[0])-both[1]))
    turn = np.max(np.abs(np.array(solo[1])[...,::-1]-both[0]))
    return (turn <= 1e-8, f"reversal error {turn:.5g}"), (diff <= 1e-8, f"replay error {diff:.5g}")


def score_and_check_plate(preds, plate):
    """Verify all physical constraints and compute 6 metrics for 5*112 gate-intervals."""
    s_end = plate["s_end"]
    geom = plate["geom"]
    q = geom.score
    v = geom.direction
    G, N = q.shape
    orders = np.array([np.lexsort((np.arange(N), q[g])) for g in range(G)])  # (G, N)

    max_bound_viol = 0.0
    max_marker_viol = 0.0
    max_dose_viol = 0.0
    max_time_viol = 0.0
    max_rank_viol = 0.0

    errs = np.zeros((5, G, 6), dtype=np.float64)
    e_prev = np.zeros((G, 9, N), dtype=np.float64)
    s_prev = np.zeros((G, 9, N), dtype=np.float64)

    for t in range(5):
        s = preds[t]
        # Constraint 1: 0 <= s <= 3 and nonnegative reconstructed markers y >= 0
        max_bound_viol = max(max_bound_viol, float(np.max(np.maximum(0.0, -s))))
        max_bound_viol = max(max_bound_viol, float(np.max(np.maximum(0.0, s - 3.0))))

        y = geom.transport(s)  # (G, 9, N, 48)
        max_marker_viol = max(max_marker_viol, float(np.max(np.maximum(0.0, -y))))

        # Constraint 2: nondecreasing in dose index
        dose_diff = s[:, 1:, :] - s[:, :-1, :]
        max_dose_viol = max(max_dose_viol, float(np.max(np.maximum(0.0, -dose_diff))))

        # Constraint 3: nondecreasing in time starting at 0
        time_diff = s - s_prev
        max_time_viol = max(max_time_viol, float(np.max(np.maximum(0.0, -time_diff))))
        s_prev = s

        # Constraint 4: reconstructed scores -phi(y) nondecreasing in untreated rank order
        with torch.no_grad():
            y_flat = torch.tensor(y.reshape(-1, 48), dtype=torch.float64)
            scores_y = -geom.phi(y_flat).numpy().reshape(G, 9, N)
        # Reorder along rank for each gate
        scores_ord = np.take_along_axis(scores_y, orders[:, None, :], axis=2)
        rank_diff = scores_ord[:, :, 1:] - scores_ord[:, :, :-1]
        max_rank_viol = max(max_rank_viol, float(np.max(np.maximum(0.0, -rank_diff))))

        # Metrics
        e = s - s_end[t]  # (G, 9, N)
        # Miss: one-sided RMS over 9 doses and N reps
        errs[t, :, 0] = np.sqrt(np.mean(np.minimum(e, 0.) ** 2, axis=(1, 2)))
        # Mean: RMS over doses of ||mean_i (e[g,d,i] * v[g,i,:])||_2
        mean_dy = np.einsum("gdn,gnm->gdm", e, v) / float(N)  # (G, 9, 48)
        errs[t, :, 1] = np.sqrt(np.mean(np.sum(mean_dy ** 2, axis=2), axis=1))
        # Local: RMS of adjacent differences along untreated rank
        e_ord = np.take_along_axis(e, orders[:, None, :], axis=2)
        errs[t, :, 2] = np.sqrt(np.mean(np.diff(e_ord, axis=2) ** 2, axis=(1, 2)))
        # Dose: RMS of e[d+1] - e[d]
        errs[t, :, 3] = np.sqrt(np.mean(np.diff(e, axis=1) ** 2, axis=(1, 2)))
        # Flux: RMS of e_t - e_{t-1}
        errs[t, :, 4] = np.sqrt(np.mean((e - e_prev) ** 2, axis=(1, 2)))
        errs[t, :, 5] = np.sqrt(np.mean(np.maximum(e, 0.) ** 2, axis=(1, 2)))
        e_prev = e

    viols = {
        "bound": max_bound_viol,
        "marker": max_marker_viol,
        "dose": max_dose_viol,
        "time": max_time_viol,
        "rank": max_rank_viol,
    }
    return errs, viols


def timed_out(*_):
    raise TimeoutError("Synchronous stream exceeded time limit")


def main():
    signal.signal(signal.SIGALRM, timed_out)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cases = []

    def add_case(family, name, passed, detail="", value=None, limit=None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if value is not None:
            entry["value"] = float(value)
        if limit is not None:
            entry["limit"] = float(limit)
        cases.append(entry)

    stage_root = Path(tempfile.mkdtemp(prefix="bme237_stage_"))
    try:
        # 1. Upstream file integrity
        int_ok, int_msg = check_upstream_integrity()
        add_case("integrity_and_contract", "upstream_file_integrity", int_ok, int_msg)

        try:
            stage_candidate(stage_root)
        except Exception as exc:
            add_case("integrity_and_contract", "geometry_inheritance_and_attributes", False, str(exc))
            add_case("integrity_and_contract", "cell_order_equivariance", False, str(exc))
            add_case("integrity_and_contract", "determinism_and_no_cross_plate_leak", False, str(exc))
            add_case("integrity_and_contract", "stream_protocol_and_finiteness", False, str(exc))
            write_outputs(cases, {})
            return

        # 2. Generate 2 probe plates (full contract shape G=112, N=40) for inheritance & replay
        probe_a = generate_plate(SEED+1, REGIMES[0], G=112, N=40)
        probe_b = generate_plate(SEED+2, REGIMES[-1], G=112, N=40)

        geo_ok, geo_msg = check_geometry_inheritance(stage_root, probe_a["packets"][0])
        add_case("integrity_and_contract", "geometry_inheritance_and_attributes", geo_ok, geo_msg)

        (anti_ok, anti_msg), (det_ok, det_msg) = check_replay(
            stage_root, probe_a, probe_b
        )
        add_case("integrity_and_contract", "cell_order_equivariance", anti_ok, anti_msg)
        add_case("integrity_and_contract", "determinism_and_no_cross_plate_leak", det_ok, det_msg)

        # Free probe plates before main 20-plate stream
        del probe_a, probe_b

        # 3. Main 20-plate synchronous streaming evaluation (one process serves all 20 plates)
        schedule = build_plate_schedule()
        regime_errs = {r: [] for r in REGIMES}
        max_viols = {"bound": 0.0, "marker": 0.0, "dose": 0.0, "time": 0.0, "rank": 0.0}

        stream_ok = True
        stream_msg = "20 plates x 5 epochs streamed cleanly"
        peak_rss_mib = 0.0
        t_stream_start = time.monotonic()

        proc = subprocess.Popen(
            [sys.executable, str(stage_root / "run.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            cwd=str(stage_root),
            env=make_clean_env(stage_root), user=65534, group=65534, extra_groups=[],
            bufsize=0,
        )
        signal.setitimer(signal.ITIMER_REAL, STREAM_WALL_LIMIT_SEC)
        try:
            for plate_idx, regime, seed in schedule:
                plate = generate_plate(seed, regime, G=112, N=40)
                preds = []
                for t in range(5):
                    pkt = plate["packets"][t]
                    frame = pack_npz_frame(pkt)
                    proc.stdin.write(frame)
                    proc.stdin.flush()

                    expected_bytes = 112 * 9 * 40 * 8
                    raw = read_exact(proc.stdout, expected_bytes)
                    peak_rss_mib = max(peak_rss_mib, read_proc_vmhwm_mib(proc.pid))
                    elapsed_now = time.monotonic() - t_stream_start
                    if elapsed_now > STREAM_WALL_LIMIT_SEC:
                        raise TimeoutError(
                            f"Stream wall limit exceeded at plate {plate_idx} epoch {t}: {elapsed_now:.1f}s"
                        )
                    arr = np.frombuffer(raw, dtype=np.float64).reshape(112, 9, 40).copy()
                    if not np.all(np.isfinite(arr)):
                        raise ValueError(f"Non-finite output at plate {plate_idx} epoch {t}")
                    preds.append(arr)

                errs, viols = score_and_check_plate(preds, plate)
                regime_errs[regime].append(errs)
                for k, val in viols.items():
                    max_viols[k] = max(max_viols[k], val)
                del plate, preds

            proc.stdin.close()
            trailing = proc.stdout.read()
            if trailing:
                raise ValueError(f"Runner emitted {len(trailing)} trailing bytes on stdout")
            _, status, rusage = os.wait4(proc.pid, 0)
            rc = os.waitstatus_to_exitcode(status)
            peak_rss_mib = max(peak_rss_mib, rusage.ru_maxrss / 1024.0)
            stderr_txt = ""
            if rc != 0:
                raise RuntimeError(f"Runner exited with code {rc}: {stderr_txt[-500:]}")
        except Exception as exc:
            stream_ok = False
            stream_msg = str(exc)
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass

        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

        stream_wall_sec = time.monotonic() - t_stream_start
        add_case("integrity_and_contract", "stream_protocol_and_finiteness", stream_ok, stream_msg)

        # Physical constraints
        if stream_ok:
            bm_viol = max(max_viols["bound"], max_viols["marker"])
            add_case(
                "physical_constraints_and_safety",
                "bounds_and_nonnegative_markers",
                bm_viol <= CONSTRAINT_TOL,
                f"bound_viol={max_viols['bound']:.3e}, marker_viol={max_viols['marker']:.3e}",
                value=bm_viol,
                limit=CONSTRAINT_TOL,
            )
            add_case(
                "physical_constraints_and_safety",
                "dose_monotonicity",
                max_viols["dose"] <= CONSTRAINT_TOL,
                f"max_viol={max_viols['dose']:.3e}",
                value=max_viols["dose"],
                limit=CONSTRAINT_TOL,
            )
            add_case(
                "physical_constraints_and_safety",
                "time_monotonicity",
                max_viols["time"] <= CONSTRAINT_TOL,
                f"max_viol={max_viols['time']:.3e}",
                value=max_viols["time"],
                limit=CONSTRAINT_TOL,
            )
            add_case(
                "physical_constraints_and_safety",
                "rank_order_preservation",
                max_viols["rank"] <= CONSTRAINT_TOL,
                f"max_viol={max_viols['rank']:.3e}",
                value=max_viols["rank"],
                limit=CONSTRAINT_TOL,
            )
        else:
            for cname in [
                "bounds_and_nonnegative_markers",
                "dose_monotonicity",
                "time_monotonicity",
                "rank_order_preservation",
            ]:
                add_case("physical_constraints_and_safety", cname, False, "stream failed")

        # Resource budgets
        add_case(
            "resource_and_runtime_budget",
            "stream_wall_time",
            stream_ok and stream_wall_sec <= STREAM_WALL_LIMIT_SEC,
            f"elapsed={stream_wall_sec:.2f}s",
            value=stream_wall_sec,
            limit=STREAM_WALL_LIMIT_SEC,
        )
        add_case(
            "resource_and_runtime_budget",
            "runner_peak_rss",
            stream_ok and peak_rss_mib <= RUNNER_RSS_LIMIT_MIB,
            f"peak_rss={peak_rss_mib:.1f} MiB",
            value=peak_rss_mib,
            limit=RUNNER_RSS_LIMIT_MIB,
        )

        # Regime and Pool SLA scoring
        summary_metrics = {}
        if stream_ok:
            reg_means = []
            for regime in REGIMES:
                # 5 plates x 5 epochs x 112 gates = 2800 gate-intervals
                stacked = np.concatenate(regime_errs[regime], axis=0)  # (25, 112, 6)
                reg_mean = stacked.mean(axis=(0, 1))  # (6,)
                reg_means.append(reg_mean)
                fam = "regime_" + regime.lower().replace(" ", "_")
                summary_metrics[regime] = {}
                for m_idx, m_name in enumerate(METRICS):
                    val = float(reg_mean[m_idx])
                    lim = float(CEILINGS[regime][m_idx])
                    summary_metrics[regime][m_name] = {
                        "value": val,
                        "limit": lim,
                        "ratio": val / lim,
                        "headroom_pct": (1.0 - val / lim) * 100.0,
                    }
                    add_case(
                        fam,
                        m_name.lower(),
                        val <= lim,
                        f"{val:.6f} <= {lim:.6f} (ratio={val/lim:.3f})",
                        value=val,
                        limit=lim,
                    )

            pool_rms = np.sqrt(np.mean(np.array(reg_means) ** 2, axis=0))
            summary_metrics["Pool"] = {}
            for m_idx, m_name in enumerate(METRICS):
                val = float(pool_rms[m_idx])
                lim = float(POOL_CEILINGS[m_idx])
                summary_metrics["Pool"][m_name] = {
                    "value": val,
                    "limit": lim,
                    "ratio": val / lim,
                    "headroom_pct": (1.0 - val / lim) * 100.0,
                }
                add_case(
                    "pooled_sla",
                    m_name.lower(),
                    val <= lim,
                    f"{val:.6f} <= {lim:.6f} (ratio={val/lim:.3f})",
                    value=val,
                    limit=lim,
                )
        else:
            for regime in REGIMES:
                fam = "regime_" + regime.lower().replace(" ", "_")
                for m_name in METRICS:
                    add_case(fam, m_name.lower(), False, "stream failed")
            for m_name in METRICS:
                add_case("pooled_sla", m_name.lower(), False, "stream failed")

        write_outputs(cases, summary_metrics, stream_wall_sec, peak_rss_mib)
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


def write_outputs(cases, summary_metrics, wall_sec=0.0, peak_rss_mib=0.0):
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    families = {}
    for c in cases:
        fam = families.setdefault(c["family"], {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if c["passed"]:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "runtime": {"stream_wall_sec": round(wall_sec, 3), "runner_peak_rss_mib": round(peak_rss_mib, 2)},
        "families": families,
        "summary_metrics": summary_metrics,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")
    print(f"VERIFIER_DONE pass={passed}/{total} fail={failed} reward={reward:.1f} wall={wall_sec:.2f}s rss={peak_rss_mib:.1f}MiB")


if __name__ == "__main__":
    main()
