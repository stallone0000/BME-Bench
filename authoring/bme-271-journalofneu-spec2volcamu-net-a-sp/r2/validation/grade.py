"""Regional response hidden verifier orchestrator."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import select
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from generator import REGIMES, profile, build_regime_schedule, generate_subject
from scoring import METRIC_ORDER, POOLED_LIMITS, REGIME_LIMITS, score_subject

EXPECTED_INSTRUMENT_SHA256 = "f409329d4c4f880ecbea38bf36fa783882ee50d658c3b38ada74b63bb065f51a"
READY_TIMEOUT_SEC = 30.0
READ_TIMEOUT_SEC = 45.0
CASCADE_TIMEOUT_SEC = 45.0
MAX_TOTAL_VMHWM_MIB = 2016.0

CANONICAL_MODEL_TEMPLATE = """import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
    def restore(self, power, lead, spectra):
        pass

    def forward(self, power, lead, spectra):
        a = self.restore(power, lead, spectra)
        return a, features(a, spectra)


class VolumeDecoder(nn.Module):
    def calibrate(self, response, basis, paired):
        pass

    def forward(self, response, atlas, mask, paired):
        basis = maps(atlas, mask)
        coeff = self.calibrate(response, basis, paired)
        return coeff, volumes(coeff, basis)


class Reconstruction(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SpectrogramEncoder()
        self.decoder = VolumeDecoder()

    def forward(self, power, lead, spectra, atlas, mask, paired):
        activity, response = self.encoder(power, lead, spectra)
        coeff, volume = self.decoder(response, atlas, mask, paired)
        return activity, coeff, volume
"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_self_vmhwm_kib() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1])
    except OSError:
        pass
    return 0


def _strip_allowed_bodies(tree: ast.Module) -> ast.Module:
    """Replace ONLY SpectrogramEncoder.restore and VolumeDecoder.calibrate bodies with `pass`."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "SpectrogramEncoder":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "restore":
                    item.body = [ast.Pass()]
        elif isinstance(node, ast.ClassDef) and node.name == "VolumeDecoder":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "calibrate":
                    item.body = [ast.Pass()]
    return tree


def check_model_ast(model_path: Path) -> tuple[bool, str]:
    try:
        src = model_path.read_text(encoding="utf-8")
        cand_tree = ast.parse(src, filename=str(model_path))
    except Exception as exc:
        return False, f"Failed to parse model.py: {type(exc).__name__}: {exc}"

    ref_tree = ast.parse(CANONICAL_MODEL_TEMPLATE, filename="<template>")
    cand_norm = ast.dump(_strip_allowed_bodies(cand_tree), include_attributes=False)
    ref_norm = ast.dump(ref_tree, include_attributes=False)
    if cand_norm != ref_norm:
        return False, "model.py enclosing AST outside restore()/calibrate() bodies differs from canonical template."
    return True, "AST boundary matches canonical model.py"


class StageWorkerClient:
    """Persistent stage worker client with strict read deadlines and stdout monitoring."""

    def __init__(self, stage: str, workspace: str, tests_dir: str):
        self.stage = stage
        self.workspace = workspace
        self.tests_dir = tests_dir
        self.proc: subprocess.Popen | None = None
        self.to_worker_fd: int | None = None
        self.from_worker_fd: int | None = None
        self.vmhwm_kib: int = 0
        self.stdout_bytes: bytes = b""
        self.stderr_bytes: bytes = b""

    def start(self) -> tuple[bool, str]:
        p2w_r, p2w_w = os.pipe()
        w2p_r, w2p_w = os.pipe()
        os.set_inheritable(p2w_r, True)
        os.set_inheritable(w2p_w, True)

        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["TORCH_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        cmd = [
            sys.executable,
            os.path.join(self.tests_dir, "stage_worker.py"),
            "--stage",
            self.stage,
            "--workspace",
            self.workspace,
            "--in-fd",
            str(p2w_r),
            "--out-fd",
            str(w2p_w),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(p2w_r, w2p_w),
            env=env,
            close_fds=True,
        )
        os.close(p2w_r)
        os.close(w2p_w)
        self.to_worker_fd = p2w_w
        self.from_worker_fd = w2p_r

        try:
            meta, _ = self._recv_msg(READY_TIMEOUT_SEC)
        except Exception as exc:
            self.close()
            return False, f"{self.stage} worker failed to signal readiness: {exc}"

        self.vmhwm_kib = max(self.vmhwm_kib, int(meta.get("vmhwm_kib", 0)))
        if meta.get("status") != "ready":
            err = meta.get("error", f"unexpected status {meta.get('status')}")
            self.close()
            return False, f"{self.stage} worker init failed: {err}"
        return True, "ready"

    def _read_exact_deadline(self, fd: int, n: int, timeout: float) -> bytes:
        chunks = []
        remaining = n
        deadline = time.monotonic() + timeout
        while remaining > 0:
            rem_time = deadline - time.monotonic()
            if rem_time <= 0.0:
                raise TimeoutError(f"{self.stage} worker timed out after {timeout:.1f}s")
            rlist, _, _ = select.select([fd], [], [], rem_time)
            if not rlist:
                raise TimeoutError(f"{self.stage} worker timed out after {timeout:.1f}s")
            data = os.read(fd, remaining)
            if not data:
                raise EOFError(f"{self.stage} worker pipe closed unexpectedly")
            chunks.append(data)
            remaining -= len(data)
        return b"".join(chunks)

    def _write_all(self, fd: int, data: bytes | memoryview) -> None:
        view = memoryview(data)
        sent = 0
        total = len(view)
        while sent < total:
            n = os.write(fd, view[sent:])
            if n <= 0:
                raise OSError("Short write to worker")
            sent += n

    def _send_msg(self, meta: dict, payload: bytes = b"") -> None:
        assert self.to_worker_fd is not None
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        header = struct.pack("<QQ", len(meta_bytes), len(payload))
        self._write_all(self.to_worker_fd, header)
        self._write_all(self.to_worker_fd, meta_bytes)
        if payload:
            self._write_all(self.to_worker_fd, payload)

    def _recv_msg(self, timeout: float) -> tuple[dict, bytes]:
        assert self.from_worker_fd is not None
        header = self._read_exact_deadline(self.from_worker_fd, 16, timeout)
        meta_len, payload_len = struct.unpack("<QQ", header)
        meta_raw = self._read_exact_deadline(self.from_worker_fd, meta_len, timeout)
        meta = json.loads(meta_raw.decode("utf-8"))
        payload = (
            self._read_exact_deadline(self.from_worker_fd, payload_len, timeout)
            if payload_len > 0
            else b""
        )
        return meta, payload

    def call(self, arrays: list[np.ndarray]) -> tuple[np.ndarray | None, str | None]:
        specs = []
        blobs = []
        for arr in arrays:
            c_arr = np.ascontiguousarray(arr)
            b = c_arr.tobytes()
            specs.append({"dtype": c_arr.dtype.str, "shape": list(c_arr.shape), "nbytes": len(b)})
            blobs.append(b)
        payload = b"".join(blobs)
        try:
            self._send_msg({"cmd": "call", "arrays": specs}, payload)
            meta, out_payload = self._recv_msg(READ_TIMEOUT_SEC)
        except Exception as exc:
            return None, f"{self.stage} communication error: {exc}"

        self.vmhwm_kib = max(self.vmhwm_kib, int(meta.get("vmhwm_kib", 0)))
        if meta.get("status") != "ok":
            return None, meta.get("error", "worker error")
        arr = np.frombuffer(out_payload, dtype=np.dtype(meta["dtype"])).reshape(tuple(meta["shape"])).copy()
        return arr, None

    def query_vmhwm(self) -> int:
        if self.proc is None or self.proc.poll() is not None:
            return self.vmhwm_kib
        try:
            self._send_msg({"cmd": "stats"})
            meta, _ = self._recv_msg(10.0)
            self.vmhwm_kib = max(self.vmhwm_kib, int(meta.get("vmhwm_kib", 0)))
        except Exception:
            pass
        return self.vmhwm_kib

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self._send_msg({"cmd": "shutdown"})
                meta, _ = self._recv_msg(5.0)
                self.vmhwm_kib = max(self.vmhwm_kib, int(meta.get("vmhwm_kib", 0)))
            except Exception:
                pass
        if self.to_worker_fd is not None:
            try:
                os.close(self.to_worker_fd)
            except OSError:
                pass
            self.to_worker_fd = None
        if self.from_worker_fd is not None:
            try:
                os.close(self.from_worker_fd)
            except OSError:
                pass
            self.from_worker_fd = None
        if self.proc is not None:
            try:
                out, err = self.proc.communicate(timeout=5.0)
                self.stdout_bytes = out or b""
                self.stderr_bytes = err or b""
            except subprocess.TimeoutExpired:
                self.proc.kill()
                out, err = self.proc.communicate()
                self.stdout_bytes = out or b""
                self.stderr_bytes = err or b""
            self.proc = None


def _validate_stage_outputs(
    a_hat: np.ndarray,
    b_hat: np.ndarray,
    v_hat: np.ndarray,
    n_epochs: int,
    m_paired: int,
    mask: np.ndarray,
) -> tuple[bool, str]:
    if a_hat.dtype not in (np.float32, np.float64):
        return False, f"restore dtype invalid: {a_hat.dtype}"
    if a_hat.shape != (n_epochs, 6, 10):
        return False, f"restore shape mismatch: {a_hat.shape} != {(n_epochs, 6, 10)}"
    if not np.isfinite(a_hat).all():
        return False, "restore returned non-finite values"
    if float(np.max(np.abs(a_hat))) > 2.0:
        return False, f"restore exceeded [-2, 2]: max abs = {float(np.max(np.abs(a_hat))):.6f}"

    if b_hat.dtype not in (np.float32, np.float64):
        return False, f"calibrate dtype invalid: {b_hat.dtype}"
    if b_hat.shape != (n_epochs - m_paired, 6):
        return False, f"calibrate shape mismatch: {b_hat.shape} != {(n_epochs - m_paired, 6)}"
    if not np.isfinite(b_hat).all():
        return False, "calibrate returned non-finite values"
    if float(np.max(np.abs(b_hat))) > 4.0:
        return False, f"calibrate exceeded [-4, 4]: max abs = {float(np.max(np.abs(b_hat))):.6f}"

    if v_hat.shape != (n_epochs - m_paired, 6, 16, 16):
        return False, f"volume shape mismatch: {v_hat.shape}"
    if not np.isfinite(v_hat).all():
        return False, "volume contains non-finite values"
    if not np.all(v_hat[:, ~mask] == 0.0):
        max_off = float(np.max(np.abs(v_hat[:, ~mask])))
        return False, f"volume non-zero off-mask: max abs = {max_off:.6e}"
    return True, "ok"


def _run_split_subject(
    w_restore: StageWorkerClient,
    w_calibrate: StageWorkerClient,
    inputs: dict,
    features_fn,
    maps_fn,
    volumes_fn,
    basis_f32: np.ndarray | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, str | None]:
    power = inputs["power"]
    lead = inputs["lead"]
    spectra = inputs["spectra"]
    atlas = inputs["atlas"]
    mask = inputs["mask"]
    paired = inputs["paired"]
    n_epochs = power.shape[0]
    m_paired = paired.shape[0]

    a_hat, err = w_restore.call([power, lead, spectra])
    if err is not None or a_hat is None:
        return None, f"restore error: {err}"
    if a_hat.shape != (n_epochs, 6, 10) or not np.isfinite(a_hat).all() or float(np.max(np.abs(a_hat))) > 2.0:
        ok, msg = _validate_stage_outputs(
            a_hat, np.zeros((n_epochs - m_paired, 6)), np.zeros((n_epochs - m_paired, 6, 16, 16)), n_epochs, m_paired, mask
        )
        if not ok:
            return None, msg

    a_hat_f64 = np.asarray(a_hat, dtype=np.float64)
    response = features_fn(a_hat_f64, spectra)
    if basis_f32 is None:
        basis_f32 = maps_fn(atlas, mask)

    b_hat, err = w_calibrate.call([response, basis_f32, paired])
    if err is not None or b_hat is None:
        return None, f"calibrate error: {err}"

    b_hat_f64 = np.asarray(b_hat, dtype=np.float64)
    v_hat_f64 = volumes_fn(b_hat_f64, np.asarray(basis_f32, dtype=np.float64))

    ok, msg = _validate_stage_outputs(a_hat, b_hat, v_hat_f64, n_epochs, m_paired, mask)
    if not ok:
        return None, msg
    return (a_hat_f64, b_hat_f64, v_hat_f64), None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--output-dir", default="/logs/verifier")
    args = parser.parse_args()

    t_start = time.monotonic()
    workspace = Path(args.workspace).resolve()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tests_dir = Path(__file__).resolve().parent

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    cases: list[dict] = []
    families: dict[str, dict] = {}

    def record_case(family: str, name: str, passed: bool, detail: str, extra: dict | None = None) -> None:
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra:
            entry["extra"] = extra
        cases.append(entry)
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "total": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 0: Static integrity checks
    # ------------------------------------------------------------------
    inst_path = workspace / "instrument.py"
    model_path = workspace / "model.py"

    inst_sha_before = _sha256_file(inst_path) if inst_path.is_file() else ""
    model_sha_before = _sha256_file(model_path) if model_path.is_file() else ""

    inst_ok = inst_sha_before == EXPECTED_INSTRUMENT_SHA256
    record_case(
        "integrity_and_boundary",
        "instrument_sha256",
        inst_ok,
        "Exact match" if inst_ok else f"SHA-256 mismatch: {inst_sha_before} != {EXPECTED_INSTRUMENT_SHA256}",
    )

    ast_ok, ast_msg = check_model_ast(model_path) if model_path.is_file() else (False, "model.py missing")
    record_case("integrity_and_boundary", "model_ast_boundary", ast_ok, ast_msg)

    # Import fixed operators from workspace instrument.py (only if present)
    sys.path.insert(0, str(workspace))
    try:
        import instrument  # noqa: E402

        features_fn = instrument.features
        maps_fn = instrument.maps
        volumes_fn = instrument.volumes
    except Exception as exc:
        record_case("integrity_and_boundary", "instrument_import", False, f"{type(exc).__name__}: {exc}")
        _write_outputs(out_dir, cases, families, {}, {}, time.monotonic() - t_start)
        return 0

    # Launch the two persistent stage workers
    w_restore = StageWorkerClient("restore", str(workspace), str(tests_dir))
    w_calibrate = StageWorkerClient("calibrate", str(workspace), str(tests_dir))

    r_ok, r_msg = w_restore.start()
    c_ok, c_msg = w_calibrate.start()
    workers_ok = r_ok and c_ok
    record_case(
        "integrity_and_boundary",
        "persistent_workers_ready",
        workers_ok,
        "Both persistent workers ready" if workers_ok else f"restore={r_msg}; calibrate={c_msg}",
    )

    metrics_summary: dict = {"regimes": {}, "pooled": {}}
    memory_info: dict = {}

    try:
        if not workers_ok:
            for reg in REGIMES:
                record_case(reg.name, f"{reg.name}_all_metrics", False, "Skipped: persistent workers failed to start")
        else:
            # ------------------------------------------------------------------
            # Interface Probe 1: (N, M) = (24, 10) cascade vs split + operator counts
            # ------------------------------------------------------------------
            probe1 = generate_subject(
                seed=20260701,
                spec=REGIMES[0],
                H=5,
                k=0.38,
                features_fn=features_fn,
                maps_fn=maps_fn,
                volumes_fn=volumes_fn,
                n_epochs=24,
                m_paired=10,
            )
            split1_res, split1_err = _run_split_subject(
                w_restore, w_calibrate, probe1["inputs"], features_fn, maps_fn, volumes_fn, probe1["truth"]["basis_f32"]
            )

            with tempfile.TemporaryDirectory(prefix="bme271_cascade_") as td:
                in_npz = os.path.join(td, "in.npz")
                out_npz = os.path.join(td, "out.npz")
                res_json = os.path.join(td, "res.json")
                np.savez(in_npz, **probe1["inputs"])

                env = os.environ.copy()
                env["OPENBLAS_NUM_THREADS"] = "1"
                env["OMP_NUM_THREADS"] = "1"
                env["MKL_NUM_THREADS"] = "1"
                env["TORCH_NUM_THREADS"] = "1"
                env["NUMEXPR_NUM_THREADS"] = "1"
                env["PYTHONDONTWRITEBYTECODE"] = "1"

                cascade_ok = False
                cascade_msg = ""
                try:
                    cp = subprocess.run(
                        [
                            sys.executable,
                            str(tests_dir / "cascade_probe.py"),
                            "--workspace",
                            str(workspace),
                            "--input-npz",
                            in_npz,
                            "--output-npz",
                            out_npz,
                            "--result-json",
                            res_json,
                        ],
                        capture_output=True,
                        timeout=CASCADE_TIMEOUT_SEC,
                        env=env,
                        check=False,
                    )
                    if cp.stdout:
                        cascade_msg = f"Cascade probe emitted stdout ({len(cp.stdout)} bytes)"
                    elif not os.path.isfile(res_json):
                        cascade_msg = f"Cascade probe produced no report (rc={cp.returncode})"
                    else:
                        crep = json.loads(Path(res_json).read_text(encoding="utf-8"))
                        if crep.get("status") != "ok":
                            cascade_msg = f"Cascade execution failed: {crep.get('error', 'unknown')}"
                        elif crep.get("counts") != {"features": 1, "maps": 1, "volumes": 1}:
                            cascade_msg = f"Operator call counts invalid: {crep.get('counts')}"
                        elif split1_err is not None or split1_res is None:
                            cascade_msg = f"Split execution on (24,10) failed: {split1_err}"
                        else:
                            cdata = np.load(out_npz)
                            ca, cb, cv = cdata["activity"], cdata["coeff"], cdata["volume"]
                            ok_c, msg_c = _validate_stage_outputs(
                                ca, cb, cv, 24, 10, probe1["inputs"]["mask"]
                            )
                            if not ok_c:
                                cascade_msg = f"Cascade output invalid: {msg_c}"
                            else:
                                sa, sb, sv = split1_res
                                da = float(np.max(np.abs(ca - sa)))
                                db = float(np.max(np.abs(cb - sb)))
                                dv = float(np.max(np.abs(cv - sv)))
                                if max(da, db, dv) <= 1e-5:
                                    cascade_ok = True
                                    cascade_msg = f"OK (max diffs: a={da:.2e}, b={db:.2e}, v={dv:.2e})"
                                else:
                                    cascade_msg = f"Cascade vs split diff > 1e-5 (a={da:.2e}, b={db:.2e}, v={dv:.2e})"
                except subprocess.TimeoutExpired:
                    cascade_msg = f"Cascade probe timed out (> {CASCADE_TIMEOUT_SEC}s)"

            record_case("integrity_and_boundary", "cascade_probe_24_10", cascade_ok, cascade_msg)

            # ------------------------------------------------------------------
            # Interface Probe 2: (N, M) = (48, 16) determinism around distractor
            # ------------------------------------------------------------------
            probe2 = generate_subject(
                seed=20260702,
                spec=REGIMES[1],
                H=6,
                k=0.40,
                features_fn=features_fn,
                maps_fn=maps_fn,
                volumes_fn=volumes_fn,
                n_epochs=48,
                m_paired=16,
            )
            distractor = generate_subject(
                seed=20260703,
                spec=REGIMES[3],
                H=4,
                k=0.31,
                features_fn=features_fn,
                maps_fn=maps_fn,
                volumes_fn=volumes_fn,
                n_epochs=48,
                m_paired=16,
            )

            det_ok = False
            det_msg = ""
            p2_first, err1 = _run_split_subject(
                w_restore, w_calibrate, probe2["inputs"], features_fn, maps_fn, volumes_fn, probe2["truth"]["basis_f32"]
            )
            if err1 is not None or p2_first is None:
                det_msg = f"First (48,16) call failed: {err1}"
            else:
                _, err_d = _run_split_subject(
                    w_restore, w_calibrate, distractor["inputs"], features_fn, maps_fn, volumes_fn, distractor["truth"]["basis_f32"]
                )
                if err_d is not None:
                    det_msg = f"Distractor (48,16) call failed: {err_d}"
                else:
                    p2_second, err2 = _run_split_subject(
                        w_restore, w_calibrate, probe2["inputs"], features_fn, maps_fn, volumes_fn, probe2["truth"]["basis_f32"]
                    )
                    if err2 is not None or p2_second is None:
                        det_msg = f"Repeat (48,16) call failed: {err2}"
                    else:
                        da = float(np.max(np.abs(p2_first[0] - p2_second[0])))
                        db = float(np.max(np.abs(p2_first[1] - p2_second[1])))
                        if max(da, db) <= 1e-7:
                            det_ok = True
                            det_msg = f"OK (max diffs: a={da:.2e}, b={db:.2e})"
                        else:
                            det_msg = f"Non-deterministic across distractor (a={da:.2e}, b={db:.2e})"

            record_case("integrity_and_boundary", "determinism_probe_48_16", det_ok, det_msg)

            # If basic split execution already fails on probes (e.g., nop / NotImplementedError), fail fast
            if split1_err is not None and err1 is not None:
                for reg in REGIMES:
                    record_case(reg.name, f"{reg.name}_all_metrics", False, f"Aborted after probe failures: {err1}")
                record_case("pooled_sla", "pooled_all_metrics", False, f"Aborted after probe failures: {err1}")
            else:
                # ------------------------------------------------------------------
                # Four Hidden Regimes (27 subjects each = 108 subjects)
                # ------------------------------------------------------------------
                regime_means: dict[str, dict[str, float]] = {}
                all_regimes_completed = True

                for r_idx, reg in enumerate(REGIMES):
                    schedule = build_regime_schedule(r_idx)
                    subj_metrics: list[dict[str, float]] = []
                    subj_errors: list[str] = []

                    for s_i, (s_seed, H, k) in enumerate(schedule):
                        subj = generate_subject(
                            seed=s_seed,
                            spec=profile(reg, s_i),
                            H=H,
                            k=k,
                            features_fn=features_fn,
                            maps_fn=maps_fn,
                            volumes_fn=volumes_fn,
                            n_epochs=144,
                            m_paired=48,
                        )
                        res, err = _run_split_subject(
                            w_restore,
                            w_calibrate,
                            subj["inputs"],
                            features_fn,
                            maps_fn,
                            volumes_fn,
                            subj["truth"]["basis_f32"],
                        )
                        if err is not None or res is None:
                            subj_errors.append(f"subj_{s_i:02d}(seed={s_seed}): {err}")
                            continue
                        a_hat_f64, b_hat_f64, v_hat_f64 = res
                        m_dict = score_subject(
                            a_hat_q=a_hat_f64[48:],
                            a_true_q=subj["truth"]["A_q"],
                            b_hat_q=b_hat_f64,
                            b_true_q=subj["truth"]["B_q"],
                            v_hat_q=v_hat_f64,
                            v_true_q=subj["truth"]["V_q"],
                            mask=subj["inputs"]["mask"],
                        )
                        subj_metrics.append(m_dict)

                    if subj_errors:
                        all_regimes_completed = False
                        record_case(
                            reg.name,
                            f"{reg.name}_valid_outputs",
                            False,
                            f"{len(subj_errors)}/27 subjects failed: {subj_errors[0]}",
                            extra={"errors": subj_errors[:5]},
                        )
                    else:
                        record_case(reg.name, f"{reg.name}_valid_outputs", True, "All 27 subjects valid")

                    if len(subj_metrics) == 27:
                        rmeans = {
                            m: float(np.mean([sm[m] for sm in subj_metrics]))
                            for m in METRIC_ORDER
                        }
                        regime_means[reg.name] = rmeans
                        metrics_summary["regimes"][reg.name] = rmeans
                        for m in METRIC_ORDER:
                            val = rmeans[m]
                            lim = REGIME_LIMITS[m]
                            ok = val <= lim
                            record_case(
                                reg.name,
                                f"{reg.name}_{m}",
                                ok,
                                f"{m}={val:.6f} <= {lim:.6f}" if ok else f"{m}={val:.6f} > {lim:.6f}",
                                extra={"value": val, "limit": lim},
                            )
                    else:
                        for m in METRIC_ORDER:
                            record_case(reg.name, f"{reg.name}_{m}", False, "Incomplete regime (subject failures)")

                # Pooled SLA checks across all 6 regimes
                if all_regimes_completed and len(regime_means) == len(REGIMES):
                    pooled = {
                        m: float(np.mean([regime_means[reg.name][m] for reg in REGIMES]))
                        for m in METRIC_ORDER
                    }
                    metrics_summary["pooled"] = pooled
                    for m in METRIC_ORDER:
                        val = pooled[m]
                        lim = POOLED_LIMITS[m]
                        ok = val <= lim
                        record_case(
                            "pooled_sla",
                            f"pooled_{m}",
                            ok,
                            f"{m}={val:.6f} <= {lim:.6f}" if ok else f"{m}={val:.6f} > {lim:.6f}",
                            extra={"value": val, "limit": lim},
                        )
                else:
                    for m in METRIC_ORDER:
                        record_case("pooled_sla", f"pooled_{m}", False, "Incomplete regimes")

        # Query peak memory BEFORE closing workers
        restore_kib = w_restore.query_vmhwm()
        calibrate_kib = w_calibrate.query_vmhwm()
        parent_kib = _read_self_vmhwm_kib()
    finally:
        w_restore.close()
        w_calibrate.close()

    # Final resource & cleanliness checks
    total_mib = (parent_kib + restore_kib + calibrate_kib) / 1024.0
    memory_info = {
        "parent_mib": round(parent_kib / 1024.0, 2),
        "restore_worker_mib": round(restore_kib / 1024.0, 2),
        "calibrate_worker_mib": round(calibrate_kib / 1024.0, 2),
        "total_mib": round(total_mib, 2),
        "limit_mib": MAX_TOTAL_VMHWM_MIB,
    }
    mem_ok = total_mib <= MAX_TOTAL_VMHWM_MIB
    record_case(
        "resource_and_cleanliness",
        "peak_memory_sum",
        mem_ok,
        f"VmHWM sum={total_mib:.2f} MiB <= {MAX_TOTAL_VMHWM_MIB:.1f} MiB"
        if mem_ok
        else f"VmHWM sum={total_mib:.2f} MiB > {MAX_TOTAL_VMHWM_MIB:.1f} MiB",
        extra=memory_info,
    )

    stdout_clean = (len(w_restore.stdout_bytes) == 0) and (len(w_calibrate.stdout_bytes) == 0)
    record_case(
        "resource_and_cleanliness",
        "worker_stdout_clean",
        stdout_clean,
        "Zero stdout from persistent workers"
        if stdout_clean
        else f"Non-empty worker stdout: restore={len(w_restore.stdout_bytes)}B, calibrate={len(w_calibrate.stdout_bytes)}B",
    )

    inst_sha_after = _sha256_file(inst_path) if inst_path.is_file() else ""
    model_sha_after = _sha256_file(model_path) if model_path.is_file() else ""
    unmodified = (inst_sha_after == inst_sha_before) and (model_sha_after == model_sha_before)
    record_case(
        "resource_and_cleanliness",
        "workspace_unmodified",
        unmodified,
        "instrument.py and model.py unchanged during verification"
        if unmodified
        else "Workspace files mutated during verification",
    )

    elapsed = time.monotonic() - t_start
    _write_outputs(out_dir, cases, families, metrics_summary, memory_info, elapsed)
    return 0


def _write_outputs(
    out_dir: Path,
    cases: list[dict],
    families: dict[str, dict],
    metrics_summary: dict,
    memory_info: dict,
    elapsed_sec: float,
) -> None:
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": round(elapsed_sec, 3),
        "memory_mib": memory_info,
        "metrics": metrics_summary,
        "families": families,
        "cases": cases,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        out_dir = Path("/logs/verifier")
        out_dir.mkdir(parents=True, exist_ok=True)
        tb = traceback.format_exc()
        err_res = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"grader_internal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "grader_internal", "name": "unhandled_exception", "passed": False, "detail": tb}],
        }
        (out_dir / "results.json").write_text(json.dumps(err_res, indent=2) + "\n", encoding="utf-8")
        (out_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
        raise SystemExit(0)
