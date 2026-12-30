"""Streaming verifier for scalp EEG recovery."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from regimes import PROFILES, EPOCHS, stream

WORKSPACE = Path(os.environ.get("VERIFIER_WORKSPACE", "/workspace"))
LOG_DIR = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
TESTS_DIR = Path(__file__).resolve().parent

# Exact frozen artifact checksums from the public contract workspace
EXPECTED_SHA256 = {
    "instrument.py": "08abdd24d5df5f426cd3d0d69ac0c8972e4705b7d7fbef4d7cf6a3d6c6f7b6fd",
    "layout.json": "091bb5c6d55247cf5ea81960b7732bad9d0690f593ad4b5ad2dda3d8b1295c12",
    "frozen.bin": "ad609d166928635e2ced3bbdb6c3bd61727ebe259adf1bd5a2a269763e84ac37",
}
BACKBONE_PREFIX_LEN = 34822
BACKBONE_PREFIX_SHA256 = "0d89c162d9f27d9273b70a45df193c1b02342a416a18c9513d395ded92462cb6"

AXES = ("voltage","slope","rhythm","local_peak","representation")
# Limits are specified in millionths.
LIMITS = [
    (118, 52, 44, 352, 35.4),
    (120, 53.5, 45.4, 340, 34),
    (134, 59, 50, 398, 47),
    (106, 47.5, 40.5, 303, 33),
]
POOL = (117, 52, 44, 341, 36.6)
MAX_MAGNITUDE = 12.0
MAX_RSS_MIB = 3072.0


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_frozen_files() -> tuple[bool, list[str]]:
    errors = []
    for fname, expected in EXPECTED_SHA256.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            errors.append(f"missing {fname}")
            continue
        actual = _sha256_bytes(fpath.read_bytes())
        if actual != expected:
            errors.append(f"modified {fname}: expected {expected}, got {actual}")

    bb_path = WORKSPACE / "backbone.py"
    if not bb_path.is_file():
        errors.append("missing backbone.py")
    else:
        raw = bb_path.read_bytes()
        if len(raw) < BACKBONE_PREFIX_LEN:
            errors.append(f"backbone.py truncated ({len(raw)} < {BACKBONE_PREFIX_LEN})")
        else:
            prefix = raw[:BACKBONE_PREFIX_LEN]
            actual = _sha256_bytes(prefix)
            if actual != BACKBONE_PREFIX_SHA256:
                errors.append(
                    f"backbone.py modified before '# Receiver extension': expected {BACKBONE_PREFIX_SHA256}, got {actual}"
                )
    return (len(errors) == 0), errors


def _load_untouched_reference_instrument(tmpdir: Path):
    """Build and load an untouched copy of Instrument(800) without executing candidate code."""
    bb_raw = (WORKSPACE / "backbone.py").read_bytes()
    prefix = bb_raw[:BACKBONE_PREFIX_LEN]
    ref_bb_src = prefix + b"\n    def recover(self, received, indices, side, sigma):\n        raise NotImplementedError\n"

    ref_dir = tmpdir / "ref_instrument"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "backbone.py").write_bytes(ref_bb_src)
    (ref_dir / "instrument.py").write_bytes((WORKSPACE / "instrument.py").read_bytes())
    (ref_dir / "layout.json").write_bytes((WORKSPACE / "layout.json").read_bytes())
    os.symlink(str(WORKSPACE / "frozen.bin"), str(ref_dir / "frozen.bin"))

    # Load ref backbone under isolated module name so we never execute candidate backbone
    spec_bb = importlib.util.spec_from_file_location("_ref_backbone_isolated", ref_dir / "backbone.py")
    mod_bb = importlib.util.module_from_spec(spec_bb)
    sys.modules["backbone"] = mod_bb
    spec_bb.loader.exec_module(mod_bb)

    spec_inst = importlib.util.spec_from_file_location("_ref_instrument_isolated", ref_dir / "instrument.py")
    mod_inst = importlib.util.module_from_spec(spec_inst)
    spec_inst.loader.exec_module(mod_inst)

    # Clean up sys.modules["backbone"] reference
    del sys.modules["backbone"]

    inst = mod_inst.Instrument(800)
    inst.eval()
    return inst


def _compute_metrics(ref_inst, X: np.ndarray, Y: np.ndarray, received: np.ndarray, ref_codes_X, ref_weights_X) -> dict[str, float]:
    D = Y.astype(np.float64) - X.astype(np.float64)
    M = np.isnan(received)

    voltage = float(np.mean(np.abs(D[M])))
    slope = float(np.mean(np.abs(D[:, :, 1:] - D[:, :, :-1])))

    # Rhythm: unwindowed length-800 real DFT, keep bins 32..120 inclusive, inverse with /800
    F_D = np.fft.rfft(D, n=800, axis=-1)
    F_D[..., :32] = 0.0
    F_D[..., 121:] = 0.0
    D_rhy = np.fft.irfft(F_D, n=800, axis=-1)
    rhythm = float(np.mean(np.abs(D_rhy)))

    # Local peak: max |D| within each aligned 50-sample interval, averaged over epochs, leads, intervals
    B = D.shape[0]
    local_peak = float(np.mean(np.max(np.abs(D.reshape(B, 19, 16, 50)), axis=-1)))

    # Representation: clean-weighted encoder code error on original grid
    with torch.no_grad():
        codes_Y, _ = ref_inst(torch.from_numpy(np.ascontiguousarray(Y, dtype=np.float32)))
    err = np.zeros((B, 3), dtype=np.float64)
    for b in range(B):
        for g in range(3):
            diff = codes_Y[g][b].detach().cpu().numpy().astype(np.float64) - ref_codes_X[g][b].detach().cpu().numpy().astype(np.float64)
            err[b, g] = float(np.mean(np.abs(diff)))
    w = ref_weights_X.detach().cpu().numpy().astype(np.float64)
    representation = float(np.mean(np.sum(w * err, axis=1)))

    return {
        "voltage": voltage,
        "slope": slope,
        "rhythm": rhythm,
        "local_peak": local_peak,
        "representation": representation,
    }


def _check_recording_integrity(Y: np.ndarray, received: np.ndarray) -> tuple[bool, list[str]]:
    errs = []
    if Y.dtype != np.float32:
        errs.append(f"wrong dtype {Y.dtype}")
    if tuple(Y.shape) != tuple(received.shape):
        errs.append(f"wrong shape {Y.shape} != {received.shape}")
        return False, errs
    if not np.isfinite(Y).all():
        errs.append("non-finite values in output")
        return False, errs
    fin = np.isfinite(received)
    if not np.array_equal(Y[fin], received[fin]):
        max_obs_diff = float(np.max(np.abs(Y[fin].astype(np.float64) - received[fin].astype(np.float64))))
        errs.append(f"finite received samples altered (max diff={max_obs_diff:.3e})")
    max_abs = float(np.max(np.abs(Y)))
    if max_abs > MAX_MAGNITUDE:
        errs.append(f"max |Y|={max_abs:.3f} exceeds {MAX_MAGNITUDE}")
    residual = np.max(np.abs(np.mean(Y.astype(np.float64)**2,axis=-1)-1))
    if residual > 2e-7:
        errs.append(f"energy deviation {residual:.7g}")
    return (len(errs) == 0), errs


class ReceiverClient:
    def __init__(self, tmpdir: Path, timeout_s: float):
        self.tmpdir = tmpdir
        self.timeout_s = timeout_s
        self.t_start = time.monotonic()
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONHASHSEED"] = "0"
        self.proc = subprocess.Popen(
            [sys.executable, str(TESTS_DIR / "receiver_worker.py"), str(WORKSPACE)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
        )
        self.init_resp = self._read_line(self._remaining())

    def _remaining(self) -> float:
        return max(1.0, self.timeout_s - (time.monotonic() - self.t_start))

    def _read_line(self, max_wait: float) -> dict:
        import select
        deadline = time.monotonic() + min(max_wait, self._remaining())
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                self.kill()
                return {"ok": False, "error": f"receiver subprocess timed out ({self.timeout_s:.0f}s)"}
            rlist, _, _ = select.select([self.proc.stdout], [], [], min(rem, 1.0))
            if rlist:
                line = self.proc.stdout.readline()
                if not line:
                    return {"ok": False, "error": f"receiver exited (rc={self.proc.poll()})"}
                return json.loads(line)
            if self.proc.poll() is not None:
                return {"ok": False, "error": f"receiver crashed (rc={self.proc.returncode})"}

    def call(self, tag: str, reset, received, indices, side, sigma) -> tuple[dict, np.ndarray | None]:
        in_path = self.tmpdir / f"in_{tag}.npz"
        out_path = self.tmpdir / f"out_{tag}.npy"
        np.savez(
            in_path,
            received=received,
            indices_0=indices[0], indices_1=indices[1], indices_2=indices[2],
            side_0=side[0], side_1=side[1], side_2=side[2],
            sigma_0=sigma[0], sigma_1=sigma[1], sigma_2=sigma[2],
        )
        try:
            self.proc.stdin.write(json.dumps({"cmd": "call", "reset": reset, "in_path": str(in_path), "out_path": str(out_path)}) + "\n")
            self.proc.stdin.flush()
            resp = self._read_line(self._remaining())
            y = None
            if resp.get("ok") and out_path.is_file():
                y = np.load(out_path)
            return resp, y
        finally:
            in_path.unlink(missing_ok=True)
            out_path.unlink(missing_ok=True)

    def close(self) -> dict:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                resp = self._read_line(self._remaining())
                self.proc.wait(timeout=5.0)
                return resp
            except Exception:
                self.kill()
                return {"ok": False, "error": "failed clean shutdown"}
        return {"ok": False, "error": f"already exited (rc={self.proc.returncode})"}

    def kill(self):
        if self.proc.poll() is None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
            except Exception:
                pass


def score(rows, ceilings):
    means = {k:float(np.mean([row[k] for row in rows])) for k in AXES}
    limits = {k:v/1e6 for k,v in zip(AXES,ceilings)}
    return dict(values=means, ceilings=limits,
                headroom_pct={k:100*(1-means[k]/limits[k]) for k in AXES},
                failed_axes=[k for k in AXES if not means[k] <= limits[k]])


def verify(root, report):
    ok, errors = _check_frozen_files()
    if not ok:
        raise ValueError(errors)
    ref = _load_untouched_reference_instrument(root)
    client = ReceiverClient(root, 600)
    cases = report["cases"]

    def call(epoch, reset):
        msg, y = client.call("current", reset, *(epoch[k] for k in ("received","indices","side","sigma")))
        if not msg.get("ok"):
            raise RuntimeError(msg.get("error","worker failed"))
        if y is None or not msg["dtype_ok"] or not msg["shape_ok"]:
            raise ValueError("expected float32 [1,19,800]")
        if msg["mutated"] or not msg["state_intact"]:
            raise ValueError("modified input or model state")
        if not np.isfinite(y).all():
            raise ValueError("nonfinite waveform")
        return y

    try:
        if not client.init_resp.get("class_ok"):
            raise RuntimeError(client.init_resp)
        # Check a two-epoch prefix twice on separate instruments.
        prefix = []
        for repeat in range(2):
            gen = stream(ref, 0, seed=201715)
            for i in range(2):
                epoch = next(gen)
                estimate = call(epoch,i==0)
                valid, issues = _check_recording_integrity(estimate,epoch["received"])
                if not valid:
                    report["errors"].append(["check",i,issues])
                if repeat == 0:
                    prefix.append(estimate)
                elif not np.array_equal(prefix[i],estimate):
                    report["errors"].append(["nonrepeatable",i])
        means = []
        for profile, (_, widths, _, _) in enumerate(PROFILES):
            hashes, rows, errors = [], [], []
            peak_energy_error = 0.
            start = time.monotonic()
            for i, epoch in enumerate(stream(ref,profile)):
                # The generator stays suspended until the returned samples
                # have been copied, checked and scored by this process.
                x = epoch["X"]
                y = call(epoch,i==0)
                hashes.append(_sha256_bytes(y.tobytes()))
                valid, issues = _check_recording_integrity(y,epoch["received"])
                peak_energy_error = max(peak_energy_error,float(np.max(abs(np.mean(y.astype("d")**2,axis=-1)-1))))
                if not valid:
                    errors.append([i,issues])
                with torch.no_grad():
                    rows.append(_compute_metrics(ref,x,y,epoch["received"],*ref(torch.from_numpy(x))))
            if len(rows) != EPOCHS:
                raise RuntimeError("incomplete stream")
            details = score(rows,LIMITS[profile])
            means.append(details["values"])
            cases.append(dict(id=list(widths),passed=not errors and not details["failed_axes"],
                              errors=errors,elapsed=time.monotonic()-start,sha256=hashes,
                              peak_energy_error=peak_energy_error,epochs=rows,**details))
        report["pooled"] = score(means,POOL)
        end = client.close()
        if not end.get("state_intact"):
            raise RuntimeError(end)
        report["peak_rss_mib"] = end["maxrss_kb"]/1024
        if report["peak_rss_mib"] > MAX_RSS_MIB:
            report["errors"].append("memory limit")
    finally:
        client.kill()


if __name__ == "__main__":
    start = time.monotonic()
    torch.set_num_threads(1)
    LOG_DIR.mkdir(parents=True,exist_ok=True)
    report = dict(errors=[],cases=[],reward=0.0)
    try:
        with tempfile.TemporaryDirectory() as d:
            verify(Path(d),report)
        if not report["errors"] and all(c["passed"] for c in report["cases"]) and not report["pooled"]["failed_axes"]:
            report["reward"] = 1.0
    except Exception as exc:
        import traceback
        traceback.print_exc()
        report["errors"].append(repr(exc))
    report["wall_time_sec"] = time.monotonic()-start
    (LOG_DIR/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    (LOG_DIR/"reward.txt").write_text(str(report["reward"])+"\n")
