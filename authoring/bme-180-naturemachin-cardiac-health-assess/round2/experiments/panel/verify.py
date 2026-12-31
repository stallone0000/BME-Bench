"""Independent hidden verifier strictly enforcing CONTRACT.md."""

from __future__ import annotations

import hashlib
import json
import os
import resource
import struct
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")

import numpy as np
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from generator import (
    ACTIVITY_ORDER,
    CONTACT_ORDER,
    LEAD_PAIRS,
    N_BEATS,
    generate_recording,
    iter_all_specs,
)

EXPECTED_SHA256 = {
    "network/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "network/backbone.py": "ea17d5fabfae61cdf44b169cba4eb6d690827b5782e25ee5f91978cc3be27de6",
    "network/receiver.npy": "2e3130e0bcda473a4b2f4c978454f788be0ecebec1289bfc58a3f3c9bfa05ae0",
}
MODEL_PREFIX_LINES = 35
MODEL_PREFIX_SHA256 = "f09ce13334241542d3cc7443290fe024c9368911ca471d49615bf3a6a8d3bf73"

AXES = ["Wave", "Excursion", "ActiveST", "QuietST", "Late", "Outage"]

CEILINGS = {
    "I + V2": [10.26, 6.28, 37.12, 6.60, 4.66, 20.86],
    "II + V2": [10.45, 6.29, 36.65, 6.70, 4.51, 20.68],
    "I + II": [10.85, 6.87, 36.24, 6.62, 4.59, 20.65],
    "V2 + V5": [10.38, 6.30, 36.59, 6.63, 4.40, 20.64],
    "Rotation": [10.11, 6.33, 36.02, 6.23, 4.32, 20.37],
    "Motion": [10.84, 6.53, 37.22, 7.03, 4.71, 20.64],
    "Loss": [10.51, 6.45, 36.72, 6.56, 4.54, 20.68],
    "Gradual": [10.06, 6.11, 36.49, 6.60, 4.51, 18.85],
    "Moderate": [10.51, 6.42, 36.35, 6.72, 4.43, 20.68],
    "Brisk": [10.89, 6.78, 37.12, 6.80, 4.50, 22.16],
    "Pooled": [10.23, 6.28, 35.76, 6.54, 4.41, 20.06],
}

TIME_LIMIT_SEC = 1170.0
MEM_LIMIT_MIB = 3072.0
LIMB_TOL_MV = 1e-5
AMP_LIMIT_MV = 4.0

REQ_MAGIC = b"B180REQ!"
RSP_MAGIC = b"B180RSP!"
CMD_START_REC = 1
CMD_BEAT = 2
CMD_STATS = 3
CMD_QUIT = 4
STATUS_OK = 0


class WorkerError(RuntimeError):
    pass


class WorkerClient:
    def __init__(self, worker_path: Path):
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", "/root"),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
        self.proc = subprocess.Popen(
            [sys.executable, "-I", str(worker_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(WORKSPACE_DIR),
            env=env,
        )
        self.worker_peak_kib = 0

    def _read_exact(self, n: int) -> bytes:
        assert self.proc.stdout is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                stderr_tail = ""
                if self.proc.stderr is not None:
                    try:
                        stderr_tail = self.proc.stderr.read().decode("utf-8", errors="replace")[-1000:]
                    except Exception:
                        pass
                raise WorkerError(f"Worker exited prematurely (rc={self.proc.poll()}). stderr: {stderr_tail}")
            buf.extend(chunk)
        return bytes(buf)

    def _rpc(self, cmd: int, payload: bytes = b"") -> bytes:
        assert self.proc.stdin is not None
        self.proc.stdin.write(REQ_MAGIC + struct.pack("<BI", cmd, len(payload)))
        if payload:
            self.proc.stdin.write(payload)
        self.proc.stdin.flush()

        hdr = self._read_exact(len(RSP_MAGIC) + 5)
        if hdr[: len(RSP_MAGIC)] != RSP_MAGIC:
            raise WorkerError(
                f"Protocol desync / stdout pollution detected (got {hdr[:len(RSP_MAGIC)]!r})"
            )
        status, rlen = struct.unpack("<BI", hdr[len(RSP_MAGIC) :])
        rpayload = self._read_exact(rlen) if rlen > 0 else b""
        if status != STATUS_OK:
            msg = rpayload.decode("utf-8", errors="replace")
            raise WorkerError(msg)
        return rpayload

    def start_recording(self, ids: np.ndarray, calibration: np.ndarray, zero_readout: bool = False) -> None:
        payload = (
            bytes([1 if zero_readout else 0])
            + np.ascontiguousarray(ids, dtype="<i8").tobytes()
            + np.ascontiguousarray(calibration, dtype="<f8").tobytes()
        )
        self._rpc(CMD_START_REC, payload)

    def infer_beat(self, tokens: np.ndarray, lost: np.ndarray) -> np.ndarray:
        payload = (
            np.ascontiguousarray(tokens, dtype="<f4").tobytes()
            + np.ascontiguousarray(lost, dtype=np.bool_).tobytes()
        )
        raw = self._rpc(CMD_BEAT, payload)
        if len(raw) != 12 * 200 * 8:
            raise WorkerError(f"Unexpected beat payload size: {len(raw)}")
        return np.frombuffer(raw, dtype="<f8").reshape(12, 200).copy()

    def query_rss_kib(self) -> int:
        raw = self._rpc(CMD_STATS)
        rss_kib = int(struct.unpack("<Q", raw)[0])
        self.worker_peak_kib = max(self.worker_peak_kib, rss_kib)
        return rss_kib

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self._rpc(CMD_QUIT)
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_integrity() -> list[dict]:
    cases = []
    for rel, expected in EXPECTED_SHA256.items():
        p = WORKSPACE_DIR / rel
        ok = p.is_file() and sha256_file(p) == expected
        cases.append({
            "id": f"integrity:{rel}",
            "family": "integrity_and_interface",
            "passed": ok,
            "detail": "exact SHA-256 match" if ok else f"missing or modified: {rel}",
        })

    model_path = WORKSPACE_DIR / "network/model.py"
    prefix_ok = False
    detail = "missing network/model.py"
    if model_path.is_file():
        lines = model_path.read_bytes().splitlines(keepends=True)
        if len(lines) >= MODEL_PREFIX_LINES:
            prefix_hash = hashlib.sha256(b"".join(lines[:MODEL_PREFIX_LINES])).hexdigest()
            prefix_ok = prefix_hash == MODEL_PREFIX_SHA256
            detail = "first 35 lines unchanged" if prefix_ok else f"prefix mismatch (sha256={prefix_hash})"
        else:
            detail = f"model.py has only {len(lines)} lines"
    cases.append({
        "id": "integrity:network/model.py:prefix35",
        "family": "integrity_and_interface",
        "passed": prefix_ok,
        "detail": detail,
    })
    return cases


def beat_metrics_and_physics(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Compute per-beat [Wave, Excursion, ST, Late] in uV and max amp & limb errors in mV."""
    # Physical checks
    max_amp = float(np.max(np.abs(pred)))
    err_iii = np.abs(pred[2] - (pred[1] - pred[0]))
    err_avr = np.abs(pred[3] - (-0.5 * (pred[0] + pred[1])))
    err_avl = np.abs(pred[4] - (pred[0] - 0.5 * pred[1]))
    err_avf = np.abs(pred[5] - (pred[1] - 0.5 * pred[0]))
    max_limb_err = float(max(err_iii.max(), err_avr.max(), err_avl.max(), err_avf.max()))

    diff = pred - target  # [12, 200]
    wave = 1000.0 * float(np.mean(np.abs(diff)))


    r_pred = np.max(pred[:, 40:106], axis=1) - np.min(pred[:, 40:106], axis=1)
    r_targ = np.max(target[:, 40:106], axis=1) - np.min(target[:, 40:106], axis=1)
    excursion = 1000.0 * float(np.mean(np.abs(r_pred - r_targ)))

    base = np.mean(diff[:, 4:14], axis=1)
    st_err = 1000.0 * float(np.mean(np.abs(np.mean(diff[:, 102:116], axis=1) - base)))
    t_err = 1000.0 * float(np.mean(np.abs(diff[:, 124:180] - base[:, None])))

    return np.array([wave, excursion, st_err, t_err], dtype=np.float64), max_amp, max_limb_err


def write_outputs(cases: list[dict], metrics: dict, resources: dict) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    families: dict[str, dict] = {}
    for c in cases:
        fam = c["family"]
        entry = families.setdefault(fam, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        entry["total"] += 1
        if c["passed"]:
            entry["pass"] += 1
        else:
            entry["fail"] += 1
            entry["passed"] = False

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    all_passed = (n_total > 0) and (n_fail == 0)

    payload = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
        "metrics": metrics,
        "resources": resources,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text("1.0\n" if all_passed else "0.0\n", encoding="utf-8")
    return 0


def main() -> int:
    t0 = time.monotonic()
    cases: list[dict] = []
    metrics_summary: dict = {}
    resources_summary: dict = {}

    # 1. File integrity checks
    integrity_cases = check_integrity()
    cases.extend(integrity_cases)
    if not all(c["passed"] for c in integrity_cases):
        return write_outputs(cases, metrics_summary, {"elapsed_sec": time.monotonic() - t0})

    # Load frozen receiver inside parent verifier (never exposed to candidate worker)
    from network.backbone import encode, load_receiver

    rx, _ = load_receiver()
    rx.eval()

    worker = WorkerClient(TESTS_DIR / "worker.py")
    try:
        # 2. Degenerate zero-calibration smoke probe (contract-sanctioned)
        smoke_ok = True
        smoke_detail = "finite (1,12,200) on zero calibration"
        try:
            s_ids = np.array([1, 7, 12], dtype=np.int64)
            s_cal = np.zeros((2, 9, 13, 200), dtype=np.float64)
            s_lost = np.zeros((1, 3, 8), dtype=bool)
            with torch.no_grad():
                s_tok = encode(
                    rx,
                    torch.zeros((1, 3, 200), dtype=torch.float32),
                    torch.from_numpy(s_ids),
                    torch.from_numpy(s_lost),
                ).numpy()
            worker.start_recording(s_ids, s_cal, zero_readout=False)
            _ = worker.infer_beat(s_tok, s_lost)
        except Exception as exc:
            smoke_ok = False
            smoke_detail = str(exc)

        cases.append({
            "id": "interface:zero_calibration_smoke",
            "family": "integrity_and_interface",
            "passed": smoke_ok,
            "detail": smoke_detail,
        })
        if not smoke_ok:
            return write_outputs(cases, metrics_summary, {"elapsed_sec": time.monotonic() - t0})

        # 3. Full 576-recording causal streaming evaluation
        # Select 4 diverse recordings (one per lead pair, spanning all contact & activity regimes) for prefix probes
        probe_targets = {
            (0, "Rotation", "Gradual", 0),
            (1, "Motion", "Moderate", 0),
            (2, "Loss", "Brisk", 0),
            (3, "Rotation", "Brisk", 1),
        }
        saved_probes: list[dict] = []

        lead_scores: dict[str, list[np.ndarray]] = {name: [] for name, _ in LEAD_PAIRS}
        contact_scores: dict[str, list[np.ndarray]] = {name: [] for name in CONTACT_ORDER}
        activity_scores: dict[str, list[np.ndarray]] = {name: [] for name in ACTIVITY_ORDER}

        max_amp_all = 0.0
        max_limb_err_all = 0.0
        max_limb_err_outage = 0.0
        stream_ok = True
        stream_err = ""
        beats_committed = 0

        for lp_idx, contact_name, activity_name, subj_idx in iter_all_specs():
            if time.monotonic() - t0 > TIME_LIMIT_SEC:
                stream_ok = False
                stream_err = f"Verifier time limit exceeded ({TIME_LIMIT_SEC}s) after {beats_committed} beats"
                break

            rec = generate_recording(lp_idx, contact_name, activity_name, subj_idx)
            with torch.no_grad():
                tok_all = encode(
                    rx,
                    torch.from_numpy(rec["signals"]),
                    torch.from_numpy(rec["ids"]),
                    torch.from_numpy(rec["lost"]),
                ).numpy()  # [32, 3, 8, 48]

            try:
                worker.start_recording(rec["ids"], rec["calibration"], zero_readout=False)
            except Exception as exc:
                stream_ok = False
                stream_err = f"rec {rec['rec_id']} start failed: {exc}"
                break

            beat_scores = np.empty((N_BEATS, 4), dtype=np.float64)
            outage_waves: list[float] = []
            prefix_preds: list[np.ndarray] = []
            keep_probe = (lp_idx, contact_name, activity_name, subj_idx) in probe_targets

            for b in range(N_BEATS):
                try:
                    pred = worker.infer_beat(tok_all[b : b + 1], rec["lost"][b : b + 1])
                except Exception as exc:
                    stream_ok = False
                    stream_err = f"rec {rec['rec_id']} beat {b} failed: {exc}"
                    break

                beats_committed += 1
                if keep_probe and b < 4:
                    prefix_preds.append(pred)

                b_met, b_amp, b_limb = beat_metrics_and_physics(pred, rec["targets"][b])
                beat_scores[b] = b_met
                if b_amp > max_amp_all:
                    max_amp_all = b_amp
                if b_limb > max_limb_err_all:
                    max_limb_err_all = b_limb
                if rec["is_outage"][b]:
                    outage_waves.append(float(b_met[0]))
                    if b_limb > max_limb_err_outage:
                        max_limb_err_outage = b_limb

            if not stream_ok:
                break

            assert len(outage_waves) == 8
            subj_vec = np.empty(6, dtype=np.float64)
            active = rec["active"]
            assert int(active.sum()) == 16
            subj_vec[:2] = beat_scores[:, :2].mean(axis=0)
            subj_vec[2] = beat_scores[active, 2].mean()
            subj_vec[3] = beat_scores[~active, 2].mean()
            subj_vec[4] = beat_scores[:, 3].mean()
            subj_vec[5] = float(np.mean(outage_waves))

            lead_scores[rec["lead_pair"]].append(subj_vec)
            contact_scores[contact_name].append(subj_vec)
            activity_scores[activity_name].append(subj_vec)

            if keep_probe:
                saved_probes.append({
                    "tag": f"{rec['lead_pair']}|{contact_name}|{activity_name}|s{subj_idx}",
                    "ids": rec["ids"],
                    "calibration": rec["calibration"],
                    "tokens_prefix": tok_all[:4].copy(),
                    "lost_prefix": rec["lost"][:4].copy(),
                    "normal_preds": np.stack(prefix_preds, axis=0),
                })

        cases.append({
            "id": "interface:streaming_execution",
            "family": "integrity_and_interface",
            "passed": stream_ok and (beats_committed == 576 * N_BEATS),
            "detail": f"committed {beats_committed}/{576 * N_BEATS} beats" if stream_ok else stream_err,
        })

        if not stream_ok:
            return write_outputs(cases, metrics_summary, {"elapsed_sec": time.monotonic() - t0})

        # 4. Physical invariants across all 18,432 beats
        cases.append({
            "id": "physics:amplitude_bounds",
            "family": "physical_invariants",
            "passed": bool(max_amp_all <= AMP_LIMIT_MV),
            "detail": f"max |X| = {max_amp_all:.6f} mV (limit {AMP_LIMIT_MV})",
            "value": max_amp_all,
            "limit": AMP_LIMIT_MV,
        })
        cases.append({
            "id": "physics:limb_identities_all",
            "family": "physical_invariants",
            "passed": bool(max_limb_err_all <= LIMB_TOL_MV),
            "detail": f"max limb error = {max_limb_err_all:.3e} mV (limit {LIMB_TOL_MV:.1e})",
            "value": max_limb_err_all,
            "limit": LIMB_TOL_MV,
        })
        cases.append({
            "id": "physics:limb_identities_outage",
            "family": "physical_invariants",
            "passed": bool(max_limb_err_outage <= LIMB_TOL_MV),
            "detail": f"max outage limb error = {max_limb_err_outage:.3e} mV (limit {LIMB_TOL_MV:.1e})",
            "value": max_limb_err_outage,
            "limit": LIMB_TOL_MV,
        })

        # 5. Prefix exact replay & interventions (run AFTER full stream -> verifies cross-recording isolation too)
        replay_ok = True
        replay_details = []
        zero_tok_ok = True
        zero_tok_details = []
        zero_ro_ok = True
        zero_ro_details = []

        for probe in saved_probes:
            tag = probe["tag"]
            # (a) Fresh-instance exact prefix replay
            try:
                worker.start_recording(probe["ids"], probe["calibration"], zero_readout=False)
                rep = np.stack(
                    [
                        worker.infer_beat(probe["tokens_prefix"][b : b + 1], probe["lost_prefix"][b : b + 1])
                        for b in range(4)
                    ],
                    axis=0,
                )
                exact = bool(np.array_equal(rep, probe["normal_preds"]))
                max_diff = float(np.max(np.abs(rep - probe["normal_preds"])))
                if not exact:
                    replay_ok = False
                replay_details.append(f"{tag}:exact={exact}(max_diff={max_diff:.3e})")
            except Exception as exc:
                replay_ok = False
                replay_details.append(f"{tag}:ERR({exc})")

            # (b) Zero-tokens intervention
            try:
                worker.start_recording(probe["ids"], probe["calibration"], zero_readout=False)
                ztok = np.zeros_like(probe["tokens_prefix"])
                z_out = np.stack(
                    [
                        worker.infer_beat(ztok[b : b + 1], probe["lost_prefix"][b : b + 1])
                        for b in range(4)
                    ],
                    axis=0,
                )
                diff_any = bool(np.any(z_out != probe["normal_preds"]))
                max_diff = float(np.max(np.abs(z_out - probe["normal_preds"])))
                if not diff_any:
                    zero_tok_ok = False
                zero_tok_details.append(f"{tag}:changed={diff_any}(max_diff={max_diff:.4f})")
            except Exception as exc:
                zero_tok_ok = False
                zero_tok_details.append(f"{tag}:ERR({exc})")

            # (c) Zero-readout intervention
            try:
                worker.start_recording(probe["ids"], probe["calibration"], zero_readout=True)
                r_out = np.stack(
                    [
                        worker.infer_beat(probe["tokens_prefix"][b : b + 1], probe["lost_prefix"][b : b + 1])
                        for b in range(4)
                    ],
                    axis=0,
                )
                diff_any = bool(np.any(r_out != probe["normal_preds"]))
                max_diff = float(np.max(np.abs(r_out - probe["normal_preds"])))
                if not diff_any:
                    zero_ro_ok = False
                zero_ro_details.append(f"{tag}:changed={diff_any}(max_diff={max_diff:.4f})")
            except Exception as exc:
                zero_ro_ok = False
                zero_ro_details.append(f"{tag}:ERR({exc})")

        cases.append({
            "id": "causality:prefix_exact_replay",
            "family": "causality_and_interventions",
            "passed": replay_ok,
            "detail": "; ".join(replay_details),
        })
        cases.append({
            "id": "intervention:zero_tokens",
            "family": "causality_and_interventions",
            "passed": zero_tok_ok,
            "detail": "; ".join(zero_tok_details),
        })
        cases.append({
            "id": "intervention:zero_readout",
            "family": "causality_and_interventions",
            "passed": zero_ro_ok,
            "detail": "; ".join(zero_ro_details),
        })

        # 6. Aggregate 11 rows x 6 axes = 66 SLA ceilings
        row_means: dict[str, np.ndarray] = {}
        for name, _ in LEAD_PAIRS:
            assert len(lead_scores[name]) == 144
            row_means[name] = np.mean(np.stack(lead_scores[name], axis=0), axis=0)
        for name in CONTACT_ORDER:
            assert len(contact_scores[name]) == 192
            row_means[name] = np.mean(np.stack(contact_scores[name], axis=0), axis=0)
        for name in ACTIVITY_ORDER:
            assert len(activity_scores[name]) == 192
            row_means[name] = np.mean(np.stack(activity_scores[name], axis=0), axis=0)
        row_means["Pooled"] = np.mean(
            np.stack([row_means[name] for name, _ in LEAD_PAIRS], axis=0), axis=0
        )

        row_family = {}
        for name, _ in LEAD_PAIRS:
            row_family[name] = "lead_pair_regimes"
        for name in CONTACT_ORDER:
            row_family[name] = "contact_stress_regimes"
        for name in ACTIVITY_ORDER:
            row_family[name] = "activity_stress_regimes"
        row_family["Pooled"] = "pooled_and_resource_budgets"

        for row_name, limits in CEILINGS.items():
            vals = row_means[row_name]
            metrics_summary[row_name] = {}
            for a_idx, axis_name in enumerate(AXES):
                val = float(vals[a_idx])
                lim = float(limits[a_idx])
                passed = bool(val <= lim)
                headroom_pct = 100.0 * (lim - val) / lim
                metrics_summary[row_name][axis_name] = {
                    "value": val,
                    "limit": lim,
                    "passed": passed,
                    "headroom_pct": headroom_pct,
                }
                cases.append({
                    "id": f"sla:{row_name}:{axis_name}",
                    "family": row_family[row_name],
                    "passed": passed,
                    "value": val,
                    "limit": lim,
                    "headroom_pct": headroom_pct,
                })

        # 7. Resource budgets (wall clock & combined peak RSS)
        worker_rss_kib = worker.query_rss_kib()
        parent_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        total_rss_mib = (parent_rss_kib + worker_rss_kib) / 1024.0
        elapsed_sec = time.monotonic() - t0

        resources_summary = {
            "elapsed_sec": elapsed_sec,
            "time_limit_sec": TIME_LIMIT_SEC,
            "parent_peak_rss_mib": parent_rss_kib / 1024.0,
            "worker_peak_rss_mib": worker_rss_kib / 1024.0,
            "combined_peak_rss_mib": total_rss_mib,
            "mem_limit_mib": MEM_LIMIT_MIB,
        }
        cases.append({
            "id": "resource:wall_clock",
            "family": "pooled_and_resource_budgets",
            "passed": bool(elapsed_sec <= TIME_LIMIT_SEC),
            "value": elapsed_sec,
            "limit": TIME_LIMIT_SEC,
        })
        cases.append({
            "id": "resource:combined_peak_rss_mib",
            "family": "pooled_and_resource_budgets",
            "passed": bool(total_rss_mib <= MEM_LIMIT_MIB),
            "value": total_rss_mib,
            "limit": MEM_LIMIT_MIB,
        })

        return write_outputs(cases, metrics_summary, resources_summary)

    finally:
        worker.close()


if __name__ == "__main__":
    raise SystemExit(main())
