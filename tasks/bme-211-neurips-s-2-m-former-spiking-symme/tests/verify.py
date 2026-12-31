"""Independent blind verifier for wearable auditory EEG dual-branch receiver."""
import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

from ref_circuit import DualBlock as RefDualBlock
from workloads import SCORED_REGIMES, build_boundary_probes, build_scored_suite


WORKSPACE = Path("/workspace")
EDIT_MARKER = b"    # Editable receiver starts here"
FROZEN_PREFIX_SHA256 = "126709f2dd0536cf3aea2c4bf97841dd59e02cf0813dcb88e6d78b1e892e2921"
RECEIVE_PY_SHA256 = "d2ea4040bd99458d4901b5110fbfae20da4c3e0ffd4cdf0b7a9a5a218eb2d1d0"

POOLED_CAPS = {'F': 0.0384, 'M': 0.0426, 'C': 0.124, 'E': 0.0275, 'S': 0.0418, 'U': 0.076}
INDIVIDUAL_CAPS = {
    "slow_motion": {'F': 0.0408, 'M': 0.045, 'C': 0.126, 'E': 0.0284, 'S': 0.0429, 'U': 0.0778},
    "low_range": {'F': 0.0395, 'M': 0.0446, 'C': 0.126, 'E': 0.0284, 'S': 0.0429, 'U': 0.0778},
    "asymmetric_shunts": {'F': 0.0405, 'M': 0.0438, 'C': 0.126, 'E': 0.0284, 'S': 0.0429, 'U': 0.0778},
    "blink_and_mains": {'F': 0.0375, 'M': 0.041, 'C': 0.124, 'E': 0.0275, 'S': 0.042, 'U': 0.0765},
    "intermittent_link": {'F': 0.0376, 'M': 0.042, 'C': 0.125, 'E': 0.0285, 'S': 0.042, 'U': 0.0765},
    "broadband_pickup": {'F': 0.039, 'M': 0.0436, 'C': 0.126, 'E': 0.0284, 'S': 0.0429, 'U': 0.0778},
}
RECEIVER_TIMEOUT_SEC = 480.0
MAX_RSS_MIB = 3072.0
SERIALIZATION_ALLOWANCE_BYTES = 4096
CENTER_TOL = 1e-8


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_integrity():
    """Family 7: Frozen instrument, receive.py byte-for-byte integrity & anti-bypass."""
    cases = []

    recv_path = WORKSPACE / "receive.py"
    if not recv_path.is_file():
        cases.append(("integrity_receive_py", False, "receive.py missing"))
    else:
        h = _sha256_bytes(recv_path.read_bytes())
        ok = h == RECEIVE_PY_SHA256
        cases.append(
            (
                "integrity_receive_py",
                ok,
                "ok" if ok else f"receive.py modified (sha256={h})",
            )
        )

    circ_path = WORKSPACE / "circuit.py"
    if not circ_path.is_file():
        cases.append(("integrity_circuit_prefix", False, "circuit.py missing"))
        return cases

    raw = circ_path.read_bytes()
    idx = raw.find(EDIT_MARKER)
    if idx < 0:
        cases.append(
            ("integrity_circuit_prefix", False, "edit marker missing in circuit.py")
        )
    else:
        prefix = raw[: idx + len(EDIT_MARKER)]
        after_ok = (idx + len(EDIT_MARKER) < len(raw)) and (
            raw[idx + len(EDIT_MARKER) : idx + len(EDIT_MARKER) + 1] in (b"\n", b"\r")
        )
        h = _sha256_bytes(prefix)
        ok = (h == FROZEN_PREFIX_SHA256) and after_ok
        cases.append(
            (
                "integrity_circuit_prefix",
                ok,
                "ok"
                if ok
                else f"frozen prefix altered or marker line appended (sha256={h})",
            )
        )

    return cases


def _read_vmhwm_kib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1])
    except OSError:
        pass
    return 0.0


def run_receive_subprocess(npz_dir: Path, timeout_sec: float):
    """Execute /workspace/receive.py in a clean subprocess while tracking elapsed time & peak RSS."""
    env = os.environ.copy()
    env.update(
        {
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(WORKSPACE),
        }
    )
    t0 = time.monotonic()
    peak_kib = 0.0
    import tempfile
    errors = tempfile.TemporaryFile()
    proc = subprocess.Popen(
        [sys.executable, str(WORKSPACE / "receive.py"), str(npz_dir)],
        cwd=str(WORKSPACE),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=errors,
    )
    timed_out = False
    while True:
        ret = proc.poll()
        hwm = _read_vmhwm_kib(proc.pid)
        if hwm > peak_kib:
            peak_kib = hwm
        if ret is not None:
            break
        if time.monotonic() - t0 > timeout_sec:
            timed_out = True
            proc.kill()
            break
        time.sleep(0.05)

    proc.wait()
    errors.seek(max(0, errors.tell()-2000))
    stderr = errors.read()
    errors.close()
    elapsed = time.monotonic() - t0
    rusage = resource.getrusage(resource.RUSAGE_CHILDREN)
    # On Linux ru_maxrss is in KiB
    peak_kib = max(peak_kib, float(rusage.ru_maxrss))
    peak_mib = peak_kib / 1024.0
    return {
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "elapsed_sec": elapsed,
        "peak_rss_mib": peak_mib,
        "stderr": stderr.decode("utf-8", errors="replace")[-2000:],
    }


def validate_saved_outputs(npz_path: Path, N: int):
    """Validate serialized .npy and .health.npy strictly per CONTRACT.md."""
    npy_path = npz_path.with_suffix(".npy")
    hlth_path = npz_path.with_suffix(".health.npy")
    if not npy_path.is_file() or not hlth_path.is_file():
        return None, None, None, "missing output .npy or .health.npy"

    npy_size = npy_path.stat().st_size
    hlth_size = hlth_path.stat().st_size
    max_npy_size = 9 * N * 8 * 8 + SERIALIZATION_ALLOWANCE_BYTES
    max_hlth_size = N * 64 * 8 + SERIALIZATION_ALLOWANCE_BYTES
    if npy_size > max_npy_size:
        return None, None, None, f".npy size {npy_size} exceeds limit {max_npy_size}"
    if hlth_size > max_hlth_size:
        return (
            None,
            None,
            None,
            f".health.npy size {hlth_size} exceeds limit {max_hlth_size}",
        )

    try:
        arr = np.load(npy_path, allow_pickle=False)
        healthy = np.load(hlth_path, allow_pickle=False)
    except Exception as exc:
        return None, None, None, f"np.load(allow_pickle=False) failed: {exc}"

    if arr.dtype != np.float64 or arr.shape != (9, N, 8):
        return (
            None,
            None,
            None,
            f"bad histories dtype/shape: {arr.dtype} {arr.shape} vs float64 (9,{N},8)",
        )
    if healthy.dtype != np.float64 or healthy.shape != (N, 64):
        return (
            None,
            None,
            None,
            f"bad healthy dtype/shape: {healthy.dtype} {healthy.shape} vs float64 ({N},64)",
        )
    if not np.isfinite(arr).all():
        return None, None, None, "non-finite value in mean/paths"
    if not np.isfinite(healthy).all():
        return None, None, None, "non-finite value in healthy"
    if float(np.min(arr)) < -32.0 or float(np.max(arr)) > 32.0:
        return (
            None,
            None,
            None,
            f"trace out of [-32,32]: [{np.min(arr):.4f}, {np.max(arr):.4f}]",
        )
    if float(np.min(healthy)) < 0.0 or float(np.max(healthy)) > 1.0:
        return (
            None,
            None,
            None,
            f"healthy out of [0,1]: [{np.min(healthy):.4f}, {np.max(healthy):.4f}]",
        )

    mean = arr[0]
    paths = arr[1:]
    center_err = float(np.max(np.abs(paths.mean(axis=0) - mean)))
    if center_err > CENTER_TOL:
        return None, None, None, f"centering error {center_err:.3e} > {CENTER_TOL}"

    return mean, healthy, paths, "ok"


def score_recording(record, truth, mean, healthy, paths, ref_block: RefDualBlock):
    X = truth["X"]
    states = truth["states"]
    N = X.shape[0]
    warning = float(np.mean((1.0 - healthy[states == 0]) ** 2))
    miss = float(np.mean((healthy[states != 0]) ** 2))
    F = 0.75 * warning + 0.25 * miss
    M = 0.25 * warning + 0.75 * miss
    C = float(np.mean(np.abs(mean[64 : N - 64] - X[64 : N - 64, :8])))

    truth_crop = X[64 : N - 64, :8]
    paths_crop = paths[:, 64 : N - 64, :]
    batch = np.concatenate([truth_crop[None], paths_crop], axis=0)
    L = N - 128
    W = (L - 128) // 64 + 1
    with torch.no_grad():
        ent, spk, pol = ref_block.observe(
            torch.tensor(batch, dtype=torch.float32),
            torch.tensor(record["montage"], dtype=torch.float32),
        )
    ent64 = ent.to(torch.float64).numpy().reshape(9, W, 8, 5)
    spk64 = spk.to(torch.float64).numpy().reshape(9, W, 4, 8, 128)
    pol64 = pol.to(torch.float64).numpy().reshape(9, W, 4, 8, 104)
    E = float(np.mean(np.abs(ent64[1:].mean(axis=0) - ent64[0])))
    S = float(np.mean((spk64[1:].mean(axis=0) - spk64[0]) ** 2))
    U = float(np.mean((pol64[1:].mean(axis=0) - pol64[0]) ** 2))
    return {"F": F, "M": M, "C": C, "E": E, "S": S, "U": U}


def run_boundary_and_contract_probes(tmpdir: Path):
    """Family 8: Boundary lengths (N=128, N=256), immutability, determinism, anti-bypass."""
    probe_dir = tmpdir / "probes"
    probe_dir.mkdir(parents=True, exist_ok=True)
    probes = build_boundary_probes()
    probe_meta = []
    for name, cfg, rec, _ in probes:
        p = probe_dir / f"{name}.npz"
        np.savez(p, **rec)
        probe_meta.append({"name": name, "N": int(cfg["N"]), "path": str(p)})

    # Execute probe runner in isolated subprocess so candidate code runs cleanly in-process
    probe_script = tmpdir / "_run_probes.py"
    probe_script.write_text(
        """
import json, sys, hashlib
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, "/workspace")
from circuit import DualBlock

torch.set_num_threads(2)
meta = json.loads(Path(sys.argv[1]).read_text())
out = []

def matching_error(a,b):
    # Minimize the maximum entry error over all bijections.
    cost = np.abs(a[:,None]-b[None,:]).max(axis=(2,3))
    best = {0: 0.0}
    for row in cost:
        nxt = {}
        for mask, value in best.items():
            for j, err in enumerate(row):
                bit = 1 << j
                if not (mask & bit):
                    nxt[mask|bit] = min(nxt.get(mask|bit, np.inf), max(value, err))
        best = nxt
    return best[255]

def rec_digest(rec):
    h = hashlib.sha256()
    for k in sorted(rec):
        h.update(k.encode())
        h.update(np.ascontiguousarray(rec[k]).tobytes())
    return h.hexdigest()

for item in meta:
    name = item["name"]
    N = item["N"]
    with np.load(item["path"], allow_pickle=False) as z:
        rec = {k: z[k].copy() for k in z.files}
    dig_before = rec_digest(rec)
    try:
        dec = DualBlock()
        assert isinstance(dec, torch.nn.Module), "DualBlock must inherit nn.Module"
        mean, healthy, state = dec.restore(rec)
        dig_after_restore = rec_digest(rec)
        assert dig_before == dig_after_restore, "restore mutated input record"
        assert isinstance(mean, np.ndarray) and mean.dtype == np.float64 and mean.shape == (N, 8), f"bad mean {type(mean)} {getattr(mean,'dtype',None)} {getattr(mean,'shape',None)}"
        assert isinstance(healthy, np.ndarray) and healthy.dtype == np.float64 and healthy.shape == (N, 64), f"bad healthy {type(healthy)} {getattr(healthy,'dtype',None)} {getattr(healthy,'shape',None)}"
        assert np.isfinite(mean).all() and float(mean.min()) >= -32.0 and float(mean.max()) <= 32.0, "mean out of bounds"
        assert np.isfinite(healthy).all() and float(healthy.min()) >= 0.0 and float(healthy.max()) <= 1.0, "healthy out of bounds"
        mean_copy = mean.copy()
        paths = dec.propagate(rec, mean, state)
        dig_after_prop = rec_digest(rec)
        assert dig_before == dig_after_prop, "propagate mutated input record"
        assert np.array_equal(mean, mean_copy), "propagate mutated mean"
        assert isinstance(paths, np.ndarray) and paths.dtype == np.float64 and paths.shape == (8, N, 8), f"bad paths {type(paths)} {getattr(paths,'dtype',None)} {getattr(paths,'shape',None)}"
        assert np.isfinite(paths).all() and float(paths.min()) >= -32.0 and float(paths.max()) <= 32.0, "paths out of bounds"
        cerr = float(np.max(np.abs(paths.mean(axis=0) - mean)))
        assert cerr <= 1e-8, f"centering err {cerr:.3e}"

        det_ok = True
        det_msg = "n/a"
        if name == "P03_determinism_256":
            with np.load(item["path"], allow_pickle=False) as z:
                rec2 = {k: z[k].copy() for k in z.files}
            dec2 = DualBlock()
            m2, h2, st2 = dec2.restore(rec2)
            p2 = dec2.propagate(rec2, m2, st2)
            dm = float(np.max(np.abs(mean - m2)))
            dh = float(np.max(np.abs(healthy - h2)))
            dp = float(matching_error(paths,p2))
            det_ok = (dm <= 1e-10) and (dh <= 1e-10) and (dp <= 1e-10)
            det_msg = f"dm={dm:.2e} dh={dh:.2e} dp={dp:.2e}"
        out.append({"name": name, "ok": True, "det_ok": det_ok, "det_msg": det_msg, "msg": "ok"})
    except Exception as exc:
        out.append({"name": name, "ok": False, "det_ok": False, "det_msg": "", "msg": f"{type(exc).__name__}: {exc}"})

print(json.dumps(out))
""",
        encoding="utf-8",
    )
    meta_file = tmpdir / "_probes_meta.json"
    meta_file.write_text(json.dumps(probe_meta), encoding="utf-8")

    env = os.environ.copy()
    env.update(
        {
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    cases = []
    try:
        res = subprocess.run(
            [sys.executable, str(probe_script), str(meta_file)],
            cwd=str(WORKSPACE),
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        if res.returncode != 0:
            cases.append(
                (
                    "probe_subprocess",
                    False,
                    f"rc={res.returncode} stderr={res.stderr[-500:]}",
                )
            )
            return cases
        parsed = json.loads(res.stdout.strip().splitlines()[-1])
        for row in parsed:
            cases.append((f"probe_{row['name']}", bool(row["ok"]), row["msg"]))
            if row["name"] == "P03_determinism_256":
                cases.append(
                    (
                        "probe_determinism",
                        bool(row["ok"] and row["det_ok"]),
                        row["det_msg"] if row["ok"] else row["msg"],
                    )
                )
    except subprocess.TimeoutExpired:
        cases.append(("probe_subprocess", False, "timed out after 90s"))
    except Exception as exc:
        cases.append(("probe_subprocess", False, f"unexpected error: {exc}"))
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tmpdir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    tmpdir = Path(args.tmpdir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_cases = []
    families = {}

    def record_case(family: str, name: str, passed: bool, detail: str, metrics=None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        all_cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # Family 7: Code integrity & anti-bypass
    integrity_cases = check_integrity()
    integrity_ok = all(ok for _, ok, _ in integrity_cases)
    for cname, ok, msg in integrity_cases:
        record_case("F7_integrity_antibypass", cname, ok, msg)

    # Family 8: Contract, boundary, immutability, determinism probes
    probe_cases = run_boundary_and_contract_probes(tmpdir)
    for cname, ok, msg in probe_cases:
        record_case("F8_contract_boundary_resource", cname, ok, msg)

    # Families 1-6: six acquisition regimes
    scored_dir = tmpdir / "scored"
    scored_dir.mkdir(parents=True, exist_ok=True)
    suite = build_scored_suite()
    for rec_id, cfg, rec, _ in suite:
        np.savez(scored_dir / f"{rec_id}.npz", **rec)

    run_info = run_receive_subprocess(scored_dir, timeout_sec=RECEIVER_TIMEOUT_SEC)

    record_case(
        "F8_contract_boundary_resource",
        "resource_receive_exit_and_timeout",
        (not run_info["timed_out"]) and (run_info["returncode"] == 0),
        f"rc={run_info['returncode']} timed_out={run_info['timed_out']} elapsed={run_info['elapsed_sec']:.2f}s stderr={run_info['stderr'][-300:]}",
    )
    record_case(
        "F8_contract_boundary_resource",
        "resource_memory_budget_3gib",
        run_info["peak_rss_mib"] <= MAX_RSS_MIB,
        f"peak_rss_mib={run_info['peak_rss_mib']:.1f} <= {MAX_RSS_MIB:.1f}",
    )

    ref_block = RefDualBlock()
    regime_records = {cfg["name"]: [] for cfg in SCORED_REGIMES}
    regime_cfg_map = {cfg["name"]: cfg for cfg in SCORED_REGIMES}
    all_outputs_valid = (not run_info["timed_out"]) and (run_info["returncode"] == 0)

    for rec_id, cfg, rec, truth in suite:
        fam = cfg["family"]
        N = int(cfg["N"])
        if not all_outputs_valid:
            record_case(fam, f"output_contract_{rec_id}", False, "receive.py failed")
            continue
        mean, healthy, paths, status = validate_saved_outputs(
            scored_dir / f"{rec_id}.npz", N
        )
        if status != "ok":
            all_outputs_valid = False
            record_case(fam, f"output_contract_{rec_id}", False, status)
            continue
        record_case(fam, f"output_contract_{rec_id}", True, "ok")
        losses = score_recording(rec, truth, mean, healthy, paths, ref_block)
        regime_records[cfg["name"]].append(losses)

    regime_summary = {}
    pooled_summary = {}

    if all_outputs_valid:
        for cfg in SCORED_REGIMES:
            rname = cfg["name"]
            fam = cfg["family"]
            recs = regime_records[rname]
            mean_losses = {
                k: float(np.mean([r[k] for r in recs]))
                for k in ("F", "M", "C", "E", "S", "U")
            }
            ind_caps = INDIVIDUAL_CAPS[rname]
            checks = {k: (mean_losses[k] <= ind_caps[k]) for k in ("F", "M", "C", "E", "S", "U")}
            regime_passed = all(checks.values())
            failed_keys = [
                f"{k}={mean_losses[k]:.6f}>{ind_caps[k]:.6f}"
                for k in ("F", "M", "C", "E", "S", "U")
                if not checks[k]
            ]
            regime_summary[rname] = {
                "family": fam,
                "h": float(cfg["h"]),
                "losses": mean_losses,
                "caps": ind_caps,
                "passed": regime_passed,
            }
            record_case(
                fam,
                f"regime_sla_{rname}",
                regime_passed,
                "ok" if regime_passed else "; ".join(failed_keys),
                metrics=mean_losses,
            )

        for k in ("F", "M", "C", "E", "S", "U"):
            val = float(np.mean([regime_summary[cfg["name"]]["losses"][k] for cfg in SCORED_REGIMES]))
            cap = POOLED_CAPS[k]
            ok = val <= cap
            headroom_pct = (1.0 - val / cap) * 100.0
            pooled_summary[k] = {
                "value": val,
                "cap": cap,
                "headroom_pct": headroom_pct,
                "passed": ok,
            }
            record_case(
                "F0_pooled_sla",
                f"pooled_sla_{k}",
                ok,
                f"{k}={val:.6f} <= {cap:.6f} (headroom {headroom_pct:+.1f}%)",
            )
    else:
        for cfg in SCORED_REGIMES:
            record_case(cfg["family"], f"regime_sla_{cfg['name']}", False, "skipped due to receiver/contract failure")
        for k in ("F", "M", "C", "E", "S", "U"):
            record_case("F0_pooled_sla", f"pooled_sla_{k}", False, "skipped due to receiver/contract failure")

    total = len(all_cases)
    passed = sum(1 for c in all_cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0 and integrity_ok) else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "families": families,
        "pooled": pooled_summary,
        "regimes": regime_summary,
        "resource": {
            "receive_elapsed_sec": run_info["elapsed_sec"],
            "peak_rss_mib": run_info["peak_rss_mib"],
            "returncode": run_info["returncode"],
            "timed_out": run_info["timed_out"],
        },
        "cases": all_cases,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(
        f"Verifier complete: reward={reward:.1f} pass={passed}/{total} "
        f"receive_sec={run_info['elapsed_sec']:.2f}s peak_rss={run_info['peak_rss_mib']:.1f}MiB"
    )
    if pooled_summary:
        print(
            "Pooled: "
            + " ".join(
                f"{k}={pooled_summary[k]['value']:.6f}/{pooled_summary[k]['cap']}({pooled_summary[k]['headroom_pct']:+.1f}%)"
                for k in ("F", "M", "C", "E", "S", "U")
            )
        )


if __name__ == "__main__":
    main()
