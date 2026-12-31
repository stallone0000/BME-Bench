"""Blind independent hidden verifier for bme-237-ismb-fast-and-scalable-wasserstein.

Implements all 8 verification families strictly from CONTRACT.md:
  1. staging_and_construction_probe (immutable file hashes + 60s Geometry/LBNN probe)
  2. equivariance_and_isolation_probe (two 120s streaming runs on tie-free plates A & B)
  3. physical_invariants_and_interface (bounds, markers >= 0, dose/time mono, rank order, RSS/time)
  4. regime_capture_shift (5 plates, 2800 gate-intervals, 6 metrics)
  5. regime_optical_jump (5 plates, 2800 gate-intervals, 6 metrics)
  6. regime_crowded_wells (5 plates, 2800 gate-intervals, 6 metrics)
  7. regime_sparse_reference (5 plates, 2800 gate-intervals, 6 metrics)
  8. pooled_multi_regime_sla (RMS across 4 regimes, 6 metrics)
"""
import hashlib
import io
import json
import os
import pwd
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

TESTS_DIR = Path(__file__).resolve().parent
REF_ENV_DIR = TESTS_DIR / "ref_env"
WORKSPACE_DIR = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

sys.path.insert(0, str(REF_ENV_DIR))
sys.path.insert(0, str(TESTS_DIR))

from panel.geometry import Geometry  # noqa: E402
from assay_gen import (  # noqa: E402
    G,
    N,
    N_DOSE,
    N_EPOCHS,
    PROBE_SEEDS,
    REGIMES,
    SCORED_SCHEDULE,
    generate_plate,
)

# Exact SHA-256 hashes of immutable workspace files (from PUBLIC-HANDOFF.md)
EXPECTED_HASHES = {
    "panel/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "panel/geometry.py": "68c56ab0cc32f5e9dea38fd09253d789283fbbc371a659c1e7f012647bbfce63",
    "panel/layers.py": "8795ca06479be21902ff7b69fbba075ab4854982a90792ff6f886c88872ceeae",
    "panel/models.py": "c2d5a38abe48cb3803748605b52afbd70efc8871936e630359beb69dbd19335c",
    "run.py": "3928f3e733b2868c8afe062d345931afdc1d625bb0dc9a19cedbe9c0b35fdd61",
}

METRICS = ("miss", "work", "local", "dose", "flux", "excess")

CEILINGS = {
    "capture_shift": {
        "miss": 0.015047,
        "work": 0.016719,
        "local": 0.004338,
        "dose": 0.009143,
        "flux": 0.021711,
        "excess": 0.016201,
    },
    "optical_jump": {
        "miss": 0.014540,
        "work": 0.016447,
        "local": 0.004057,
        "dose": 0.008787,
        "flux": 0.020970,
        "excess": 0.015080,
    },
    "crowded_wells": {
        "miss": 0.017131,
        "work": 0.018784,
        "local": 0.004683,
        "dose": 0.010794,
        "flux": 0.024161,
        "excess": 0.018612,
    },
    "sparse_reference": {
        "miss": 0.017665,
        "work": 0.022488,
        "local": 0.004747,
        "dose": 0.010316,
        "flux": 0.026736,
        "excess": 0.019516,
    },
    "pool": {
        "miss": 0.015911,
        "work": 0.018435,
        "local": 0.004380,
        "dose": 0.009605,
        "flux": 0.023089,
        "excess": 0.017138,
    },
}

INVARIANT_TOL = 1e-8
EQUIVARIANCE_TOL = 1e-8
CONSTRUCTION_TIMEOUT = 60.0
PROBE_STREAM_TIMEOUT = 120.0
SCORED_STREAM_TIMEOUT = 600.0
MAX_RSS_MIB = 3072.0
REPLY_NBYTES = G * N_DOSE * N * 8


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_npz_bytes(packet: dict) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **packet)
    return buf.getvalue()


def get_nobody_ids():
    pw = pwd.getpwnam("nobody")
    return pw.pw_uid, pw.pw_gid


def read_vmhwm_mib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return 0.0


def read_exact_with_deadline(fd: int, nbytes: int, deadline: float) -> bytes:
    chunks = []
    got = 0
    while got < nbytes:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Timed out waiting for {nbytes} bytes (got {got})")
        rlist, _, _ = select.select([fd], [], [], min(rem, 0.5))
        if not rlist:
            continue
        chunk = os.read(fd, nbytes - got)
        if not chunk:
            raise EOFError(f"Unexpected EOF from runner after {got}/{nbytes} bytes")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def write_all_with_deadline(fd: int, payload: bytes, deadline: float) -> None:
    view = memoryview(payload)
    sent = 0
    total = len(payload)
    while sent < total:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Timed out writing request ({sent}/{total} bytes)")
        _, wlist, _ = select.select([], [fd], [], min(rem, 0.5))
        if not wlist:
            continue
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("Broken pipe while writing to runner stdin")
        sent += n


def make_candidate_env(cand_tmp: Path) -> dict:
    return {
        "PATH": os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"),
        "HOME": str(cand_tmp),
        "TMPDIR": str(cand_tmp),
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "CUDA_VISIBLE_DEVICES": "",
    }


def stage_candidate(stage_dir: Path, cand_tmp: Path) -> tuple[bool, str]:
    ot_src = WORKSPACE_DIR / "panel" / "ot.py"
    if not ot_src.is_file():
        return False, "Missing /workspace/panel/ot.py"

    # Verify immutable workspace files were not tampered with
    tampered = []
    for rel, expected in EXPECTED_HASHES.items():
        ws_file = WORKSPACE_DIR / rel
        if not ws_file.is_file():
            tampered.append(f"{rel}:missing")
        else:
            actual = sha256_file(ws_file)
            if actual != expected:
                tampered.append(f"{rel}:hash_mismatch")

    # Stage ONLY clean verified ref_env files + /workspace/panel/ot.py
    (stage_dir / "panel").mkdir(parents=True, exist_ok=True)
    for rel, expected in EXPECTED_HASHES.items():
        ref_file = REF_ENV_DIR / rel
        if sha256_file(ref_file) != expected:
            return False, f"Internal verifier ref_env mismatch for {rel}"
        dst = stage_dir / rel
        shutil.copyfile(ref_file, dst)
        os.chmod(dst, 0o644)

    ot_dst = stage_dir / "panel" / "ot.py"
    shutil.copyfile(ot_src, ot_dst)
    os.chmod(ot_dst, 0o644)
    os.chmod(stage_dir, 0o755)
    os.chmod(stage_dir / "panel", 0o755)

    uid, gid = get_nobody_ids()
    cand_tmp.mkdir(parents=True, exist_ok=True)
    os.chown(cand_tmp, uid, gid)
    os.chmod(cand_tmp, 0o700)

    if tampered:
        return False, f"Tampered immutable workspace files: {', '.join(tampered)}"
    return True, "Staged clean ref_env + /workspace/panel/ot.py"


def run_construction_probe(stage_dir: Path, cand_tmp: Path, packet: dict) -> tuple[bool, str]:
    """Run the 60s isolated construction & geometry probe as unprivileged nobody."""
    probe_code = r"""
import io, json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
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
    errors.append("Transport.__init__ overrides Geometry.__init__")
if Transport.field is not Geometry.field:
    errors.append("Transport.field overrides Geometry.field")
if Transport.transport is not Geometry.transport:
    errors.append("Transport.transport overrides Geometry.transport")
if not callable(getattr(Transport, "fit_distance_function", None)):
    errors.append("Transport.fit_distance_function is not callable")

geom = Geometry(data)
model = Transport(data)

if not isinstance(model.phi, LBNN):
    errors.append(f"model.phi is {type(model.phi).__name__}, expected LBNN")
if not np.array_equal(model.source, data["x"]):
    errors.append("model.source does not exactly match input x")

score_diff = float(np.max(np.abs(model.score - geom.score)))
dir_diff = float(np.max(np.abs(model.direction - geom.direction)))
rng = np.random.default_rng(42)
steps = rng.uniform(0.0, 3.0, size=(data["x"].shape[0], 9, data["x"].shape[1]))
tr_diff = float(np.max(np.abs(model.transport(steps) - geom.transport(steps))))

if score_diff > 1e-12:
    errors.append(f"score max abs diff {score_diff:.3e} > 1e-12")
if dir_diff > 1e-12:
    errors.append(f"direction max abs diff {dir_diff:.3e} > 1e-12")
if tr_diff > 1e-12:
    errors.append(f"transport max abs diff {tr_diff:.3e} > 1e-12")

print(json.dumps({
    "ok": len(errors) == 0,
    "errors": errors,
    "score_diff": score_diff,
    "dir_diff": dir_diff,
    "tr_diff": tr_diff,
}))
"""
    uid, gid = get_nobody_ids()
    payload = pack_npz_bytes(packet)
    try:
        res = subprocess.run(
            [sys.executable, "-c", probe_code, str(stage_dir)],
            input=payload,
            capture_output=True,
            timeout=CONSTRUCTION_TIMEOUT,
            cwd=str(cand_tmp),
            env=make_candidate_env(cand_tmp),
            user=uid,
            group=gid,
        )
    except subprocess.TimeoutExpired:
        return False, f"Construction probe timed out after {CONSTRUCTION_TIMEOUT}s"
    except Exception as exc:
        return False, f"Construction probe failed to launch: {exc}"

    if res.returncode != 0:
        err_tail = res.stderr.decode("utf-8", errors="replace")[-600:]
        return False, f"Construction probe exited {res.returncode}: {err_tail}"
    try:
        out = json.loads(res.stdout.decode("utf-8").strip().splitlines()[-1])
    except Exception as exc:
        return False, f"Malformed construction probe output: {exc}"
    if not out.get("ok"):
        return False, "; ".join(out.get("errors", ["unknown failure"]))
    return True, (
        f"score_diff={out['score_diff']:.2e}, dir_diff={out['dir_diff']:.2e}, "
        f"tr_diff={out['tr_diff']:.2e}"
    )


def run_streaming_session(
    stage_dir: Path,
    cand_tmp: Path,
    packet_sequence: list[dict],
    timeout_sec: float,
    on_reply=None,
):
    """Run one unprivileged synchronous run.py streaming session.

    Strictly enforces zero lookahead: packet k+1 is serialized and sent ONLY AFTER
    the complete reply for packet k has been received and passed to on_reply.
    Returns dict with keys: ok, error, replies, wall_sec, peak_rss_mib, stderr_tail.
    """
    uid, gid = get_nobody_ids()
    t_start = time.monotonic()
    deadline = t_start + timeout_sec
    peak_rss_mib = 0.0
    replies = []

    proc = subprocess.Popen(
        [sys.executable, str(stage_dir / "run.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(cand_tmp),
        env=make_candidate_env(cand_tmp),
        user=uid,
        group=gid,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    stdin_fd = proc.stdin.fileno()
    stdout_fd = proc.stdout.fileno()

    try:
        for idx, pkt in enumerate(packet_sequence):
            npz_bytes = pack_npz_bytes(pkt)
            header = struct.pack("<Q", len(npz_bytes))
            write_all_with_deadline(stdin_fd, header + npz_bytes, deadline)

            raw_reply = read_exact_with_deadline(stdout_fd, REPLY_NBYTES, deadline)
            rss = read_vmhwm_mib(proc.pid)
            if rss > peak_rss_mib:
                peak_rss_mib = rss

            arr = np.frombuffer(raw_reply, dtype="<f8").reshape((G, N_DOSE, N)).copy()
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values returned at request index {idx}")
            if on_reply is not None:
                on_reply(idx, arr)
            else:
                replies.append(arr)

        # Close stdin -> signal EOF, check zero trailing stdout bytes and clean exit
        proc.stdin.close()
        rem = max(0.5, deadline - time.monotonic())
        rlist, _, _ = select.select([stdout_fd], [], [], min(rem, 5.0))
        extra = b""
        if rlist:
            extra = os.read(stdout_fd, 64)
        rss = read_vmhwm_mib(proc.pid)
        if rss > peak_rss_mib:
            peak_rss_mib = rss

        rem = max(0.5, deadline - time.monotonic())
        rc = proc.wait(timeout=rem)
        stderr_bytes = proc.stderr.read()
        stderr_tail = stderr_bytes.decode("utf-8", errors="replace")[-800:]

        if extra:
            return {
                "ok": False,
                "error": f"Runner emitted {len(extra)} unexpected trailing bytes on stdout",
                "replies": replies,
                "wall_sec": time.monotonic() - t_start,
                "peak_rss_mib": peak_rss_mib,
                "stderr_tail": stderr_tail,
            }
        if rc != 0:
            return {
                "ok": False,
                "error": f"Runner exited with code {rc}: {stderr_tail}",
                "replies": replies,
                "wall_sec": time.monotonic() - t_start,
                "peak_rss_mib": peak_rss_mib,
                "stderr_tail": stderr_tail,
            }
        return {
            "ok": True,
            "error": None,
            "replies": replies,
            "wall_sec": time.monotonic() - t_start,
            "peak_rss_mib": peak_rss_mib,
            "stderr_tail": stderr_tail,
        }
    except Exception as exc:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            _, err_b = proc.communicate(timeout=5.0)
            stderr_tail = err_b.decode("utf-8", errors="replace")[-800:]
        except Exception:
            stderr_tail = ""
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}; stderr={stderr_tail}",
            "replies": replies,
            "wall_sec": time.monotonic() - t_start,
            "peak_rss_mib": peak_rss_mib,
            "stderr_tail": stderr_tail,
        }


def check_physical_invariants_epoch(
    geom: Geometry,
    rank_order: np.ndarray,
    s_curr: np.ndarray,
    s_prev: np.ndarray,
    verify_lbnn_direct: bool = False,
) -> dict:
    """Evaluate all physical invariants on one epoch reply without any repair."""
    bounds_viol = max(
        float(np.max(np.maximum(0.0 - s_curr, 0.0))),
        float(np.max(np.maximum(s_curr - 3.0, 0.0))),
    )
    y = geom.transport(s_curr)  # (G, 9, N, 48)
    marker_viol = float(np.max(np.maximum(-y, 0.0)))

    dose_diff = np.diff(s_curr, axis=1)  # (G, 8, N)
    dose_mono_viol = float(np.max(np.maximum(-dose_diff, 0.0)))

    time_diff = s_curr - s_prev
    time_mono_viol = float(np.max(np.maximum(-time_diff, 0.0)))

    # Reconstructed scores -phi(y): exact q + s inside [0, 3] (verified to <1e-11 per plate),
    # plus direct LBNN forward pass whenever bounds_viol > 0 or verify_lbnn_direct is True.
    if verify_lbnn_direct or bounds_viol > 0.0:
        with torch.no_grad():
            y_flat = torch.from_numpy(np.ascontiguousarray(y.reshape(-1, 48)))
            neg_phi_y = (-geom.phi(y_flat)).numpy().reshape((G, N_DOSE, N))
    else:
        neg_phi_y = geom.score[:, None, :] + s_curr
    scores_ranked = np.take_along_axis(neg_phi_y, rank_order[:, None, :], axis=2)
    rank_diff = np.diff(scores_ranked, axis=2)
    rank_order_viol = float(np.max(np.maximum(-rank_diff, 0.0)))

    return {
        "bounds_viol": bounds_viol,
        "marker_viol": marker_viol,
        "dose_mono_viol": dose_mono_viol,
        "time_mono_viol": time_mono_viol,
        "rank_order_viol": rank_order_viol,
    }


def compute_epoch_metrics(s_pred: np.ndarray, s_true: np.ndarray, e_prev: np.ndarray, rank_order: np.ndarray) -> dict:
    """Compute the 6 CONTRACT.md metrics per gate for one epoch (returns arrays of shape (G,))."""
    e = s_pred - s_true  # (G, 9, N)
    e_rank = np.take_along_axis(e, rank_order[:, None, :], axis=2)

    miss = np.sqrt(np.mean(np.maximum(-e, 0.0) ** 2, axis=(1, 2)))
    work = np.sqrt(np.mean(np.mean(e, axis=2) ** 2, axis=1))
    local = np.sqrt(np.mean(np.diff(e_rank, axis=2) ** 2, axis=(1, 2)))
    dose = np.sqrt(np.mean(np.diff(e, axis=1) ** 2, axis=(1, 2)))
    flux = np.sqrt(np.mean((e - e_prev) ** 2, axis=(1, 2)))
    excess = np.sqrt(np.mean(np.maximum(e, 0.0) ** 2, axis=(1, 2)))

    return {
        "miss": miss,
        "work": work,
        "local": local,
        "dose": dose,
        "flux": flux,
        "excess": excess,
        "e": e,
    }


def make_case(family: str, name: str, passed: bool, detail: str, metrics: dict | None = None) -> dict:
    c = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
    if metrics is not None:
        c["metrics"] = metrics
    return c


def write_results(cases: list[dict], extra_summary: dict) -> float:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass

    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
            families[fam]["passed"] = False

    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
    payload = {
        "reward": reward,
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "summary": extra_summary,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    return reward


def main() -> int:
    t_all = time.monotonic()
    cases = []
    extra_summary = {}

    tmp_root = Path(tempfile.mkdtemp(prefix="bme_verify_"))
    try:
        os.chmod(tmp_root, 0o755)
        stage_dir = tmp_root / "stage"
        cand_tmp = tmp_root / "cand_tmp"

        # ------------------------------------------------------------------
        # Family 1: staging_and_construction_probe
        # ------------------------------------------------------------------
        staged_ok, staged_msg = stage_candidate(stage_dir, cand_tmp)
        cases.append(make_case("staging_and_construction_probe", "pristine_environment_hashes", staged_ok, staged_msg))

        if not staged_ok:
            # Record remaining mandatory cases as failed so counts stay consistent
            cases.append(make_case("staging_and_construction_probe", "construction_and_geometry_probe", False, "Skipped due to staging failure"))
            for fam, cname in [
                ("equivariance_and_isolation_probe", "plate_b_order_independence_and_determinism"),
                ("equivariance_and_isolation_probe", "plate_a_cell_relabeling_equivariance"),
                ("physical_invariants_and_interface", "stream_protocol_and_finiteness"),
                ("physical_invariants_and_interface", "substrate_bounds_and_nonnegative_markers"),
                ("physical_invariants_and_interface", "dose_and_time_monotonicity"),
                ("physical_invariants_and_interface", "rank_order_preservation"),
                ("physical_invariants_and_interface", "resource_and_wall_budget"),
            ]:
                cases.append(make_case(fam, cname, False, "Skipped due to staging failure"))
            for reg in REGIMES:
                for m in METRICS:
                    cases.append(make_case(f"regime_{reg}", f"{reg}_{m}", False, "Skipped due to staging failure"))
            for m in METRICS:
                cases.append(make_case("pooled_multi_regime_sla", f"pool_{m}", False, "Skipped due to staging failure"))
            write_results(cases, {"total_verify_sec": round(time.monotonic() - t_all, 3)})
            return 0

        # Generate construction probe packet (1 epoch)
        c_reg, c_seed = PROBE_SEEDS["construction"]
        c_plate = generate_plate(c_seed, c_reg, Geometry, n_epochs=1)
        c_ok, c_msg = run_construction_probe(stage_dir, cand_tmp, c_plate["packets"][0])
        cases.append(make_case("staging_and_construction_probe", "construction_and_geometry_probe", c_ok, c_msg))

        # ------------------------------------------------------------------
        # Family 2: equivariance_and_isolation_probe
        # ------------------------------------------------------------------
        a_reg, a_seed = PROBE_SEEDS["plate_A"]
        b_reg, b_seed = PROBE_SEEDS["plate_B"]
        plate_A = generate_plate(a_seed, a_reg, Geometry, n_epochs=2)
        plate_B = generate_plate(b_seed, b_reg, Geometry, n_epochs=2)

        def reverse_cell_axis(pkt: dict) -> dict:
            out = dict(pkt)
            out["x"] = pkt["x"][:, ::-1, :].copy()
            return out

        seq_run1 = [
            plate_B["packets"][0],
            plate_B["packets"][1],
            reverse_cell_axis(plate_A["packets"][0]),
            reverse_cell_axis(plate_A["packets"][1]),
        ]
        seq_run2 = [
            plate_A["packets"][0],
            plate_A["packets"][1],
            plate_B["packets"][0],
            plate_B["packets"][1],
        ]

        res_run1 = run_streaming_session(stage_dir, cand_tmp, seq_run1, PROBE_STREAM_TIMEOUT)
        res_run2 = run_streaming_session(stage_dir, cand_tmp, seq_run2, PROBE_STREAM_TIMEOUT)

        if res_run1["ok"] and res_run2["ok"]:
            b_diff = max(
                float(np.max(np.abs(res_run1["replies"][0] - res_run2["replies"][2]))),
                float(np.max(np.abs(res_run1["replies"][1] - res_run2["replies"][3]))),
            )
            a_diff = max(
                float(np.max(np.abs(res_run1["replies"][2][:, :, ::-1] - res_run2["replies"][0]))),
                float(np.max(np.abs(res_run1["replies"][3][:, :, ::-1] - res_run2["replies"][1]))),
            )
            b_ok = b_diff <= EQUIVARIANCE_TOL
            a_ok = a_diff <= EQUIVARIANCE_TOL
            cases.append(make_case(
                "equivariance_and_isolation_probe",
                "plate_b_order_independence_and_determinism",
                b_ok,
                f"max_abs_diff={b_diff:.3e} (tol={EQUIVARIANCE_TOL:.1e})",
                {"max_abs_diff": b_diff, "run1_sec": round(res_run1["wall_sec"], 3), "run2_sec": round(res_run2["wall_sec"], 3)},
            ))
            cases.append(make_case(
                "equivariance_and_isolation_probe",
                "plate_a_cell_relabeling_equivariance",
                a_ok,
                f"max_abs_diff={a_diff:.3e} (tol={EQUIVARIANCE_TOL:.1e})",
                {"max_abs_diff": a_diff},
            ))
        else:
            err_msg = f"run1_err={res_run1['error']} | run2_err={res_run2['error']}"
            cases.append(make_case("equivariance_and_isolation_probe", "plate_b_order_independence_and_determinism", False, err_msg))
            cases.append(make_case("equivariance_and_isolation_probe", "plate_a_cell_relabeling_equivariance", False, err_msg))

        # ------------------------------------------------------------------
        # Families 3..8: Complete 20-Plate Scored Synchronous Stream (600 s wall limit)
        # ------------------------------------------------------------------
        t_scored_start = time.monotonic()

        # Generate all 20 interleaved plates (generation is included in 600s scored wall budget per CONTRACT.md)
        scored_plates = []
        scored_packets = []
        for reg, seed in SCORED_SCHEDULE:
            pl = generate_plate(seed, reg, Geometry, n_epochs=N_EPOCHS)
            scored_plates.append(pl)
            scored_packets.extend(pl["packets"])
        gen_sec = time.monotonic() - t_scored_start

        # State accumulators for streaming scoring and invariants
        regime_metric_sums = {reg: {m: 0.0 for m in METRICS} for reg in REGIMES}
        regime_gate_counts = {reg: 0 for reg in REGIMES}
        max_viols = {
            "bounds_viol": 0.0,
            "marker_viol": 0.0,
            "dose_mono_viol": 0.0,
            "time_mono_viol": 0.0,
            "rank_order_viol": 0.0,
        }
        prev_pred = [None]
        prev_err = [None]

        def handle_scored_reply(req_idx: int, s_pred: np.ndarray) -> None:
            p_idx = req_idx // N_EPOCHS
            t_idx = req_idx % N_EPOCHS
            pl = scored_plates[p_idx]
            if t_idx == 0:
                prev_pred[0] = np.zeros((G, N_DOSE, N), dtype=np.float64)
                prev_err[0] = np.zeros((G, N_DOSE, N), dtype=np.float64)

            inv = check_physical_invariants_epoch(
                pl["geom"],
                pl["rank_order"],
                s_pred,
                prev_pred[0],
                verify_lbnn_direct=(t_idx == N_EPOCHS - 1),
            )
            for k, val in inv.items():
                if val > max_viols[k]:
                    max_viols[k] = val

            met = compute_epoch_metrics(s_pred, pl["truth"][t_idx], prev_err[0], pl["rank_order"])
            reg = pl["regime"]
            for m in METRICS:
                regime_metric_sums[reg][m] += float(np.sum(met[m]))
            regime_gate_counts[reg] += G

            prev_pred[0] = s_pred
            prev_err[0] = met["e"]

        rem_scored_timeout = max(1.0, SCORED_STREAM_TIMEOUT - (time.monotonic() - t_scored_start))
        scored_res = run_streaming_session(
            stage_dir,
            cand_tmp,
            scored_packets,
            rem_scored_timeout,
            on_reply=handle_scored_reply,
        )
        scored_total_sec = time.monotonic() - t_scored_start

        stream_ok = scored_res["ok"] and all(regime_gate_counts[r] == 2800 for r in REGIMES)
        cases.append(make_case(
            "physical_invariants_and_interface",
            "stream_protocol_and_finiteness",
            stream_ok,
            "All 100 synchronous responses valid" if stream_ok else f"Stream error: {scored_res['error']}",
            {"gen_sec": round(gen_sec, 3), "stream_sec": round(scored_res["wall_sec"], 3)},
        ))

        if stream_ok:
            bm_ok = max_viols["bounds_viol"] <= INVARIANT_TOL and max_viols["marker_viol"] <= INVARIANT_TOL
            cases.append(make_case(
                "physical_invariants_and_interface",
                "substrate_bounds_and_nonnegative_markers",
                bm_ok,
                f"bounds_viol={max_viols['bounds_viol']:.3e}, marker_viol={max_viols['marker_viol']:.3e}",
                {"bounds_viol": max_viols["bounds_viol"], "marker_viol": max_viols["marker_viol"]},
            ))

            mono_ok = max_viols["dose_mono_viol"] <= INVARIANT_TOL and max_viols["time_mono_viol"] <= INVARIANT_TOL
            cases.append(make_case(
                "physical_invariants_and_interface",
                "dose_and_time_monotonicity",
                mono_ok,
                f"dose_mono_viol={max_viols['dose_mono_viol']:.3e}, time_mono_viol={max_viols['time_mono_viol']:.3e}",
                {"dose_mono_viol": max_viols["dose_mono_viol"], "time_mono_viol": max_viols["time_mono_viol"]},
            ))

            rank_ok = max_viols["rank_order_viol"] <= INVARIANT_TOL
            cases.append(make_case(
                "physical_invariants_and_interface",
                "rank_order_preservation",
                rank_ok,
                f"rank_order_viol={max_viols['rank_order_viol']:.3e}",
                {"rank_order_viol": max_viols["rank_order_viol"]},
            ))

            res_ok = scored_total_sec <= SCORED_STREAM_TIMEOUT and scored_res["peak_rss_mib"] <= MAX_RSS_MIB
            cases.append(make_case(
                "physical_invariants_and_interface",
                "resource_and_wall_budget",
                res_ok,
                f"wall={scored_total_sec:.2f}s/{SCORED_STREAM_TIMEOUT:.0f}s, peak_rss={scored_res['peak_rss_mib']:.1f}/{MAX_RSS_MIB:.0f} MiB",
                {"scored_total_sec": round(scored_total_sec, 3), "peak_rss_mib": round(scored_res["peak_rss_mib"], 2)},
            ))

            # Compute regime arithmetic means and pooled RMS
            regime_means = {}
            for reg in REGIMES:
                regime_means[reg] = {}
                for m in METRICS:
                    val = regime_metric_sums[reg][m] / float(regime_gate_counts[reg])
                    ceil = CEILINGS[reg][m]
                    passed = val <= ceil
                    headroom_pct = 100.0 * (ceil - val) / ceil
                    regime_means[reg][m] = val
                    cases.append(make_case(
                        f"regime_{reg}",
                        f"{reg}_{m}",
                        passed,
                        f"{val:.6f} <= {ceil:.6f} (headroom {headroom_pct:+.1f}%)",
                        {"value": val, "ceiling": ceil, "headroom_pct": round(headroom_pct, 2)},
                    ))

            pool_vals = {}
            for m in METRICS:
                val = float(np.sqrt(np.mean([regime_means[reg][m] ** 2 for reg in REGIMES])))
                ceil = CEILINGS["pool"][m]
                passed = val <= ceil
                headroom_pct = 100.0 * (ceil - val) / ceil
                pool_vals[m] = val
                cases.append(make_case(
                    "pooled_multi_regime_sla",
                    f"pool_{m}",
                    passed,
                    f"{val:.6f} <= {ceil:.6f} (headroom {headroom_pct:+.1f}%)",
                    {"value": val, "ceiling": ceil, "headroom_pct": round(headroom_pct, 2)},
                ))

            extra_summary = {
                "total_verify_sec": round(time.monotonic() - t_all, 3),
                "scored_total_sec": round(scored_total_sec, 3),
                "gen_sec": round(gen_sec, 3),
                "stream_sec": round(scored_res["wall_sec"], 3),
                "peak_rss_mib": round(scored_res["peak_rss_mib"], 2),
                "max_violations": max_viols,
                "regime_means": regime_means,
                "pool": pool_vals,
            }
        else:
            for cname in [
                "substrate_bounds_and_nonnegative_markers",
                "dose_and_time_monotonicity",
                "rank_order_preservation",
                "resource_and_wall_budget",
            ]:
                cases.append(make_case("physical_invariants_and_interface", cname, False, "Skipped due to scored stream failure"))
            for reg in REGIMES:
                for m in METRICS:
                    cases.append(make_case(f"regime_{reg}", f"{reg}_{m}", False, "Skipped due to scored stream failure"))
            for m in METRICS:
                cases.append(make_case("pooled_multi_regime_sla", f"pool_{m}", False, "Skipped due to scored stream failure"))
            extra_summary = {
                "total_verify_sec": round(time.monotonic() - t_all, 3),
                "scored_total_sec": round(scored_total_sec, 3),
                "stream_error": scored_res["error"],
            }

        write_results(cases, extra_summary)
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
