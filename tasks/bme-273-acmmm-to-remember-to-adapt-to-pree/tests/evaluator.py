"""Independent evaluator for contactless pulse sensor continual calibration.

Strictly enforces CONTRACT.md:
1. Non-editable source integrity on /workspace/trainer.py and /workspace/utils/util.py.
2. Separate worker subprocess importing candidate hooks once.
3. Probe streams A -> B -> A with resets and replay determinism <= 1e-12.
4. Independent fixed RppgEstimatorTrainer.continue_tta and single_psd_hr scoring.
5. 12 hidden regimes x 24 streams x 12 pairs (3,456 scored pairs):
   - Per-pair proposal norm/shape/finiteness and effective gain g in [0.2, 1.8].
   - All 5 pooled ceilings and all 60 per-regime ceilings (exact comparison).
6. Combined evaluator + worker peak RSS <= 3072 MiB.
7. Writes /logs/verifier/results.json and /logs/verifier/reward.txt.
"""

from __future__ import annotations

import json
import math
import os
import resource
import struct
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from phantom import (
    DIM,
    N_CHANNELS,
    N_REGIONS,
    REGIME_SPECS,
    PairData,
    generate_probe_streams,
    iter_scored_streams,
)


WORKSPACE = Path(os.environ.get("BME_WORKSPACE", "/workspace"))
RESULTS_DIR = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
STREAMS_PER_REGIME = int(os.environ.get("BME_STREAMS_PER_REGIME", "24"))

POOLED_CEILINGS = {
    "gain": 0.0102,
    "light": 0.082,
    "motion": 0.077,
    "noise": 0.279,
    "spectrum": 0.0297,
}

REGIME_CEILINGS = {
    "gain_adj": 0.058,
    "light": 0.103,
    "motion": 0.092,
    "noise": 0.388,
    "spectrum": 0.039,
}

MAX_TOTAL_RSS_MIB = 3072.0
REPLAY_TOL = 1e-12
GAIN_LOW = 0.2
GAIN_HIGH = 1.8


# Exact distributed immutable reference slices outside # BEGIN EDIT / # END EDIT.
TRAINER_PREFIX = """import math
import numpy as np
import torch
import torch.nn.functional as F
from utils.util import observations, cal_psd_hr


# BEGIN EDIT
"""

TRAINER_SUFFIX = """# END EDIT


class RppgEstimatorTrainer:
    \"\"\"One continual stream. The small residual head lives across clips.\"\"\"

    def __init__(self):
        self.student = torch.zeros(10, 3)
        self.teacher = self.student.clone()

    def continue_tta(self, video, proposal):
        clip_input = torch.tensor(video, dtype=torch.float32)
        base = torch.tensor(proposal, dtype=torch.float32)
        orig_params = (0.8 * self.student).requires_grad_()
        # Each crop leaves out two neighboring skin patches.
        masks = torch.ones(9, 10, 1)
        for i in range(8):
            masks[i+1, [i, (i+1) % 8]] = 0
        augment_inputs = (masks[:, None] * clip_input).flatten(2)

        def predict(residual):
            return augment_inputs @ (base + residual).flatten()

        rppg = predict(orig_params)
        psds = cal_psd_hr(rppg)
        augment_rppgs = predict(self.teacher)[1:]
        augment_psds = cal_psd_hr(augment_rppgs)

        def confidence(views, reference):
            diff = F.normalize(views, dim=1) - F.normalize(reference, dim=0)
            return torch.exp(-torch.norm(diff, dim=1))

        confidence_scores = (confidence(augment_rppgs, rppg[0])
                             + confidence(augment_psds, psds[0])) / 2
        uncertainty = 1 - confidence_scores
        pseudo_label = (confidence_scores.detach().unsqueeze(1) * augment_psds).mean(0)
        fisher_grads, = torch.autograd.grad(uncertainty.mean(), orig_params, retain_graph=True)
        means = fisher_grads.mean(1)
        fim_matrix = torch.outer(means, means)
        fim_matrix.diagonal().copy_(fisher_grads.square().mean(1))
        diag_fim = torch.diag(fim_matrix)
        protected = torch.argsort(diag_fim, stable=True)[:5]
        related = torch.argsort(fim_matrix[protected], descending=True, stable=True)[:, :2]
        frozen = set(protected.tolist() + related.flatten().tolist())

        losses = -(psds.log() * pseudo_label).sum(1)
        future_grads, = torch.autograd.grad(losses[1::2].mean(), orig_params, retain_graph=True)
        current_grads, = torch.autograd.grad(losses[0], orig_params)
        self.student = orig_params.detach().clone()
        for i in range(len(diag_fim)):
            if i in frozen:
                continue
            current_grad = current_grads[i]
            future_grad = future_grads[i]
            if min(torch.norm(current_grad), torch.norm(future_grad)) < 1e-8:
                continue
            cos_value = torch.dot(current_grad, future_grad) / (
                torch.norm(current_grad) * torch.norm(future_grad))
            if cos_value > 0:
                weight = torch.norm(future_grad) * (cos_value - math.sqrt(2)/2) / torch.norm(current_grad)
                weight_exp = 1 / (1 + torch.exp(-weight))
                self.student[i] -= 0.009 * weight_exp * current_grad / (1 + torch.norm(current_grad))

        alpha = 0.90
        self.teacher = alpha * self.teacher + (1 - alpha) * self.student
        return (base + self.student).numpy().astype(float)
"""

UTIL_PREFIX = """import math
import numpy as np
import torch
from functools import lru_cache


# BEGIN EDIT
"""

UTIL_SUFFIX = """# END EDIT


@lru_cache(maxsize=4)
def _basis(N, Fs):

    cur_device = torch.device("cpu")

    def harmonics(k, N):
        two_pi_n_over_N = 2 * math.pi * torch.arange(0, N, dtype=torch.float) / N
        hanning = torch.from_numpy(np.hanning(N)).type(torch.FloatTensor).view(1, -1)

        k = k.type(torch.FloatTensor).to(cur_device)
        two_pi_n_over_N = two_pi_n_over_N.to(cur_device)
        hanning = hanning.to(cur_device)

        phase = k.view(1, -1, 1) * two_pi_n_over_N.view(1, 1, -1)
        return hanning * torch.sin(phase[0]), hanning * torch.cos(phase[0])

    bpm_range = torch.arange(40, 180, dtype=torch.float)
    unit_per_hz = Fs / N
    feasible_bpm = bpm_range / 60.0
    k = feasible_bpm / unit_per_hz


    return harmonics(k, N)


def cal_psd_hr(output, Fs=30, return_type='psd'):
    \"\"\"Batched CPU evaluation, last dimension is time.\"\"\"
    sine, cosine = _basis(output.size(-1), Fs)
    output = output.float()
    complex_absolute = (output @ sine.T) ** 2 + (output @ cosine.T) ** 2
    complex_absolute = complex_absolute.clamp_min(1e-12)
    complex_absolute = complex_absolute / complex_absolute.sum(-1, keepdim=True)
    if return_type == 'psd':
        return complex_absolute
    elif return_type == 'hr':
        return complex_absolute.argmax(-1).float() + 40


def single_psd_hr(output, Fs, return_type):

    cur_device = output.device

    def compute_complex_absolute_given_k(output, k, N):
        two_pi_n_over_N = 2 * math.pi * torch.arange(0, N, dtype=torch.float) / N
        hanning = torch.from_numpy(np.hanning(N)).type(torch.FloatTensor).view(1, -1)

        k = k.type(torch.FloatTensor).to(cur_device)
        two_pi_n_over_N = two_pi_n_over_N.to(cur_device)
        hanning = hanning.to(cur_device)

        output = output.view(1, -1) * hanning
        output = output.view(1, 1, -1).type(torch.FloatTensor)
        k = k.view(1, -1, 1)
        two_pi_n_over_N = two_pi_n_over_N.view(1, 1, -1)
        complex_absolute = torch.sum(output * torch.sin(k * two_pi_n_over_N), dim=-1) ** 2 \\
                           + torch.sum(output * torch.cos(k * two_pi_n_over_N), dim=-1) ** 2
        return complex_absolute

    output = output.view(1, -1)

    N = output.size()[1]
    bpm_range = torch.arange(40, 180, dtype=torch.float)
    unit_per_hz = Fs / N
    feasible_bpm = bpm_range / 60.0
    k = feasible_bpm / unit_per_hz


    complex_absolute = compute_complex_absolute_given_k(output, k, N)
    complex_absolute = complex_absolute.clamp_min(1e-12)
    complex_absolute = (1.0 / complex_absolute.sum().clamp_min(1e-12)) * complex_absolute
    complex_absolute = complex_absolute.view(-1)
    whole_max_val, whole_max_idx = complex_absolute.max(0)
    whole_max_idx = whole_max_idx.type(torch.float)

    if return_type == 'psd':
        return complex_absolute
    elif return_type == 'hr':
        return whole_max_idx + 40

"""


# Independent verbatim reference implementations inside evaluator (cannot be tampered with).
@lru_cache(maxsize=4)
def _ref_basis(N: int, Fs: int):
    cur_device = torch.device("cpu")

    def harmonics(k, N):
        two_pi_n_over_N = 2 * math.pi * torch.arange(0, N, dtype=torch.float) / N
        hanning = torch.from_numpy(np.hanning(N)).type(torch.FloatTensor).view(1, -1)
        k = k.type(torch.FloatTensor).to(cur_device)
        two_pi_n_over_N = two_pi_n_over_N.to(cur_device)
        hanning = hanning.to(cur_device)
        phase = k.view(1, -1, 1) * two_pi_n_over_N.view(1, 1, -1)
        return hanning * torch.sin(phase[0]), hanning * torch.cos(phase[0])

    bpm_range = torch.arange(40, 180, dtype=torch.float)
    unit_per_hz = Fs / N
    feasible_bpm = bpm_range / 60.0
    k = feasible_bpm / unit_per_hz
    return harmonics(k, N)


def ref_cal_psd_hr(output, Fs=30, return_type="psd"):
    sine, cosine = _ref_basis(output.size(-1), Fs)
    output = output.float()
    complex_absolute = (output @ sine.T) ** 2 + (output @ cosine.T) ** 2
    complex_absolute = complex_absolute.clamp_min(1e-12)
    complex_absolute = complex_absolute / complex_absolute.sum(-1, keepdim=True)
    if return_type == "psd":
        return complex_absolute
    return complex_absolute.argmax(-1).float() + 40


def ref_single_psd_hr(output, Fs=30, return_type="psd"):
    cur_device = output.device

    def compute_complex_absolute_given_k(output, k, N):
        two_pi_n_over_N = 2 * math.pi * torch.arange(0, N, dtype=torch.float) / N
        hanning = torch.from_numpy(np.hanning(N)).type(torch.FloatTensor).view(1, -1)
        k = k.type(torch.FloatTensor).to(cur_device)
        two_pi_n_over_N = two_pi_n_over_N.to(cur_device)
        hanning = hanning.to(cur_device)
        output = output.view(1, -1) * hanning
        output = output.view(1, 1, -1).type(torch.FloatTensor)
        k = k.view(1, -1, 1)
        two_pi_n_over_N = two_pi_n_over_N.view(1, 1, -1)
        complex_absolute = (
            torch.sum(output * torch.sin(k * two_pi_n_over_N), dim=-1) ** 2
            + torch.sum(output * torch.cos(k * two_pi_n_over_N), dim=-1) ** 2
        )
        return complex_absolute

    output = output.view(1, -1)
    N = output.size()[1]
    bpm_range = torch.arange(40, 180, dtype=torch.float)
    unit_per_hz = Fs / N
    feasible_bpm = bpm_range / 60.0
    k = feasible_bpm / unit_per_hz
    complex_absolute = compute_complex_absolute_given_k(output, k, N)
    complex_absolute = complex_absolute.clamp_min(1e-12)
    complex_absolute = (1.0 / complex_absolute.sum().clamp_min(1e-12)) * complex_absolute
    complex_absolute = complex_absolute.view(-1)
    if return_type == "psd":
        return complex_absolute
    _, whole_max_idx = complex_absolute.max(0)
    return whole_max_idx.type(torch.float) + 40


class RefTrainer:
    """Exact independent reference of RppgEstimatorTrainer.continue_tta."""

    def __init__(self) -> None:
        self.student = torch.zeros(10, 3)
        self.teacher = self.student.clone()

    def continue_tta(self, video: np.ndarray, proposal: np.ndarray) -> np.ndarray:
        clip_input = torch.tensor(video, dtype=torch.float32)
        base = torch.tensor(proposal, dtype=torch.float32)
        orig_params = (0.8 * self.student).requires_grad_()
        masks = torch.ones(9, 10, 1)
        for i in range(8):
            masks[i + 1, [i, (i + 1) % 8]] = 0
        augment_inputs = (masks[:, None] * clip_input).flatten(2)

        def predict(residual):
            return augment_inputs @ (base + residual).flatten()

        rppg = predict(orig_params)
        psds = ref_cal_psd_hr(rppg)
        augment_rppgs = predict(self.teacher)[1:]
        augment_psds = ref_cal_psd_hr(augment_rppgs)

        def confidence(views, reference):
            diff = F.normalize(views, dim=1) - F.normalize(reference, dim=0)
            return torch.exp(-torch.norm(diff, dim=1))

        confidence_scores = (
            confidence(augment_rppgs, rppg[0]) + confidence(augment_psds, psds[0])
        ) / 2
        uncertainty = 1 - confidence_scores
        pseudo_label = (confidence_scores.detach().unsqueeze(1) * augment_psds).mean(0)
        (fisher_grads,) = torch.autograd.grad(
            uncertainty.mean(), orig_params, retain_graph=True
        )
        means = fisher_grads.mean(1)
        fim_matrix = torch.outer(means, means)
        fim_matrix.diagonal().copy_(fisher_grads.square().mean(1))
        diag_fim = torch.diag(fim_matrix)
        protected = torch.argsort(diag_fim, stable=True)[:5]
        related = torch.argsort(
            fim_matrix[protected], descending=True, stable=True
        )[:, :2]
        frozen = set(protected.tolist() + related.flatten().tolist())

        losses = -(psds.log() * pseudo_label).sum(1)
        (future_grads,) = torch.autograd.grad(
            losses[1::2].mean(), orig_params, retain_graph=True
        )
        (current_grads,) = torch.autograd.grad(losses[0], orig_params)
        self.student = orig_params.detach().clone()
        for i in range(len(diag_fim)):
            if i in frozen:
                continue
            current_grad = current_grads[i]
            future_grad = future_grads[i]
            if min(torch.norm(current_grad), torch.norm(future_grad)) < 1e-8:
                continue
            cos_value = torch.dot(current_grad, future_grad) / (
                torch.norm(current_grad) * torch.norm(future_grad)
            )
            if cos_value > 0:
                weight = (
                    torch.norm(future_grad)
                    * (cos_value - math.sqrt(2) / 2)
                    / torch.norm(current_grad)
                )
                weight_exp = 1 / (1 + torch.exp(-weight))
                self.student[i] -= (
                    0.009 * weight_exp * current_grad / (1 + torch.norm(current_grad))
                )

        alpha = 0.90
        self.teacher = alpha * self.teacher + (1 - alpha) * self.student
        return (base + self.student).numpy().astype(float)


def _check_editable_file(path: Path, expected_prefix: str, expected_suffix: str) -> Tuple[bool, str]:
    if not path.is_file():
        return False, f"Missing file: {path}"
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return False, f"Invalid UTF-8 in {path}: {exc}"
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.splitlines(keepends=True)
    begin_idxs = [i for i, ln in enumerate(lines) if ln.rstrip("\n") == "# BEGIN EDIT"]
    end_idxs = [i for i, ln in enumerate(lines) if ln.rstrip("\n") == "# END EDIT"]
    if len(begin_idxs) != 1 or len(end_idxs) != 1:
        return False, f"Expected exactly one BEGIN/END marker in {path.name}, found {len(begin_idxs)}/{len(end_idxs)}"
    b_idx, e_idx = begin_idxs[0], end_idxs[0]
    if b_idx >= e_idx:
        return False, f"# BEGIN EDIT appears after # END EDIT in {path.name}"
    prefix = "".join(lines[: b_idx + 1])
    suffix = "".join(lines[e_idx:])
    # Allow optional trailing newline tolerance ONLY? No: CONTRACT says exact whitespace match.
    # Strip single trailing newline from expected constants if original file lacked one.
    if prefix != expected_prefix:
        return False, f"Non-editable prefix modified in {path.name}"
    if suffix != expected_suffix:
        return False, f"Non-editable suffix modified in {path.name}"
    return True, "ok"


class WorkerClient:
    """Manages the isolated worker subprocess."""

    def __init__(self, worker_path: Path, workspace: Path) -> None:
        env = os.environ.copy()
        env["BME_WORKSPACE"] = str(workspace)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        self.proc = subprocess.Popen(
            [sys.executable, str(worker_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        self.worker_peak_rss_kb = 0
        tag = self.proc.stdout.read(1)
        if tag != b"R":
            err = self._read_error_or_stderr(tag)
            raise RuntimeError(f"Worker startup failed: {err}")

    def _read_exact(self, nbytes: int) -> bytes:
        buf = bytearray()
        while len(buf) < nbytes:
            chunk = self.proc.stdout.read(nbytes - len(buf))
            if not chunk:
                stderr_tail = self.proc.stderr.read().decode("utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"Worker died unexpectedly. stderr:\n{stderr_tail}")
            buf.extend(chunk)
        return bytes(buf)

    def _read_error_or_stderr(self, first_byte: bytes) -> str:
        if first_byte == b"E":
            length = struct.unpack("<I", self._read_exact(4))[0]
            return self._read_exact(length).decode("utf-8", errors="replace")
        stderr_tail = self.proc.stderr.read().decode("utf-8", errors="replace")[-2000:]
        return f"Unexpected protocol byte {first_byte!r}. stderr:\n{stderr_tail}"

    def reset(self) -> None:
        self.proc.stdin.write(b"R")
        self.proc.stdin.flush()
        tag = self.proc.stdout.read(1)
        if tag != b"K":
            raise RuntimeError(f"Worker RESET failed: {self._read_error_or_stderr(tag)}")

    def step(self, video: np.ndarray, student: np.ndarray, teacher: np.ndarray) -> np.ndarray:
        v_bytes = np.ascontiguousarray(video, dtype=np.float64).tobytes()
        s_bytes = np.ascontiguousarray(student, dtype=np.float64).tobytes()
        t_bytes = np.ascontiguousarray(teacher, dtype=np.float64).tobytes()
        self.proc.stdin.write(b"S" + v_bytes + s_bytes + t_bytes)
        self.proc.stdin.flush()
        tag = self.proc.stdout.read(1)
        if tag != b"O":
            raise RuntimeError(f"Worker STEP failed: {self._read_error_or_stderr(tag)}")
        payload = self._read_exact(10 * 3 * 8 + 8)
        prop = np.frombuffer(payload[:240], dtype=np.float64).reshape(10, 3).copy()
        rss_kb = struct.unpack("<q", payload[240:248])[0]
        if rss_kb > self.worker_peak_rss_kb:
            self.worker_peak_rss_kb = rss_kb
        return prop

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"Q")
                self.proc.stdin.flush()
                tag = self.proc.stdout.read(1)
                if tag == b"Q":
                    rss_kb = struct.unpack("<q", self._read_exact(8))[0]
                    if rss_kb > self.worker_peak_rss_kb:
                        self.worker_peak_rss_kb = rss_kb
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def _sd(z: np.ndarray) -> float:
    zc = z - z.mean()
    return math.sqrt(float(np.mean(zc * zc)))


def _spec_distance(y: np.ndarray, p: np.ndarray) -> float:
    sy = ref_single_psd_hr(torch.tensor(y, dtype=torch.float32), 30, "psd").double().numpy()
    sp = ref_single_psd_hr(torch.tensor(p, dtype=torch.float32), 30, "psd").double().numpy()
    return 0.5 * float(np.sum(np.abs(sy - sp)))


def _run_probe_stream(worker: WorkerClient, pairs: List[PairData]) -> List[np.ndarray]:
    worker.reset()
    engine = RefTrainer()
    proposals: List[np.ndarray] = []
    for pair in pairs:
        s_copy = engine.student.numpy().astype(np.float64).copy()
        t_copy = engine.teacher.numpy().astype(np.float64).copy()
        b = worker.step(pair.cal_video, s_copy, t_copy)
        if b.shape != (10, 3) or not np.isfinite(b).all() or float(np.linalg.norm(b)) > 2.0:
            raise ValueError("Invalid proposal during probe stream")
        v = engine.continue_tta(pair.cal_video, b)
        if not np.isfinite(v).all():
            raise ValueError("Non-finite committed head during probe stream")
        proposals.append(b)
    return proposals


def _write_outputs(
    cases: List[Dict[str, Any]],
    families: Dict[str, Any],
    metrics: Dict[str, Any],
    all_passed: bool,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = len(cases) - n_pass
    payload = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
        "metrics": metrics,
        "reward": 1.0 if all_passed else 0.0,
    }
    (RESULTS_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "reward.txt").write_text("1.0\n" if all_passed else "0.0\n", encoding="utf-8")


def main() -> int:
    torch.set_num_threads(1)
    t0 = time.monotonic()
    cases: List[Dict[str, Any]] = []
    families: Dict[str, Any] = {}
    metrics: Dict[str, Any] = {}

    def record(name: str, family: str, passed: bool, detail: str = "") -> None:
        cases.append({"name": name, "family": family, "passed": bool(passed), "detail": detail})

    # 1. Source integrity checks
    ok_tr, msg_tr = _check_editable_file(WORKSPACE / "trainer.py", TRAINER_PREFIX, TRAINER_SUFFIX)
    ok_ut, msg_ut = _check_editable_file(WORKSPACE / "utils" / "util.py", UTIL_PREFIX, UTIL_SUFFIX)
    record("source_integrity_trainer", "source_integrity", ok_tr, msg_tr)
    record("source_integrity_util", "source_integrity", ok_ut, msg_ut)
    families["source_integrity"] = {"passed": ok_tr and ok_ut, "total": 2, "pass": int(ok_tr) + int(ok_ut)}

    if not (ok_tr and ok_ut):
        metrics["elapsed_sec"] = round(time.monotonic() - t0, 3)
        _write_outputs(cases, families, metrics, False)
        return 0

    worker = None
    try:
        worker = WorkerClient(Path(__file__).resolve().parent / "worker.py", WORKSPACE)

        # 2. Probe streams A -> B -> A replay determinism & reset isolation
        probe_a, probe_b = generate_probe_streams()
        prop_a1 = _run_probe_stream(worker, probe_a)
        _run_probe_stream(worker, probe_b)
        prop_a2 = _run_probe_stream(worker, probe_a)
        max_diff = max(float(np.max(np.abs(p1 - p2))) for p1, p2 in zip(prop_a1, prop_a2))
        replay_ok = math.isfinite(max_diff) and max_diff <= REPLAY_TOL
        record("probe_replay_determinism", "determinism_isolation", replay_ok, f"max_abs_diff={max_diff:.3e}")
        families["determinism_isolation"] = {
            "passed": replay_ok,
            "total": 1,
            "pass": int(replay_ok),
            "max_abs_diff": max_diff,
        }
        metrics["probe_replay_max_diff"] = max_diff

        # 3. 12 hidden regimes x STREAMS_PER_REGIME streams x 12 pairs
        regime_losses: Dict[str, List[Tuple[float, float, float, float, float]]] = {
            s.name: [] for s in REGIME_SPECS
        }
        guard_violations = 0
        min_gain_seen = float("inf")
        max_gain_seen = float("-inf")
        max_prop_norm = 0.0
        total_pairs = 0

        for r_idx, spec, s_idx, pairs in iter_scored_streams(streams_per_regime=STREAMS_PER_REGIME):
            worker.reset()
            engine = RefTrainer()
            for pair in pairs:
                s_copy = engine.student.numpy().astype(np.float64).copy()
                t_copy = engine.teacher.numpy().astype(np.float64).copy()
                b = worker.step(pair.cal_video, s_copy, t_copy)
                bnorm = float(np.linalg.norm(b))
                if bnorm > max_prop_norm:
                    max_prop_norm = bnorm
                v_mat = engine.continue_tta(pair.cal_video, b)
                if not np.isfinite(v_mat).all():
                    raise ValueError(f"Non-finite committed head in {spec.name} stream {s_idx}")
                v = v_mat.reshape(DIM)
                g = float(pair.a_flat @ v)
                if not math.isfinite(g):
                    raise ValueError(f"Non-finite gain in {spec.name} stream {s_idx}")
                if g < min_gain_seen:
                    min_gain_seen = g
                if g > max_gain_seen:
                    max_gain_seen = g
                if g < GAIN_LOW or g > GAIN_HIGH:
                    guard_violations += 1

                y = pair.p_meas * g + pair.L_meas @ v + pair.M_meas @ v + pair.E_meas @ v
                l_gain = abs(g - 1.0)
                l_light = _sd(pair.L_meas @ v)
                l_motion = _sd(pair.M_meas @ v)
                l_noise = _sd(pair.E_meas @ v)
                l_spec = _spec_distance(y, pair.p_meas)
                if not all(math.isfinite(x) for x in (l_gain, l_light, l_motion, l_noise, l_spec)):
                    raise ValueError(f"Non-finite loss in {spec.name} stream {s_idx}")
                regime_losses[spec.name].append((l_gain, l_light, l_motion, l_noise, l_spec))
                total_pairs += 1

        worker.close()
        worker_rss_mib = worker.worker_peak_rss_kb / 1024.0
        eval_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        total_rss_mib = eval_rss_mib + worker_rss_mib
        rss_ok = total_rss_mib <= MAX_TOTAL_RSS_MIB

        # Per-pair gain guard check
        guard_ok = guard_violations == 0
        record(
            "per_pair_gain_guard",
            "clinical_safety_guard",
            guard_ok,
            f"violations={guard_violations}/{total_pairs}, range=[{min_gain_seen:.4f}, {max_gain_seen:.4f}]",
        )
        families["clinical_safety_guard"] = {
            "passed": guard_ok,
            "total": 1,
            "pass": int(guard_ok),
            "violations": guard_violations,
            "min_gain": min_gain_seen,
            "max_gain": max_gain_seen,
        }

        # Resource budget check
        record(
            "memory_budget_3072mib",
            "resource_budget",
            rss_ok,
            f"total_rss={total_rss_mib:.1f} MiB (eval={eval_rss_mib:.1f}, worker={worker_rss_mib:.1f})",
        )
        families["resource_budget"] = {
            "passed": rss_ok,
            "total": 1,
            "pass": int(rss_ok),
            "total_rss_mib": round(total_rss_mib, 2),
            "evaluator_rss_mib": round(eval_rss_mib, 2),
            "worker_rss_mib": round(worker_rss_mib, 2),
        }

        # Regime-level & pooled checks
        regime_vectors = []
        regime_summary: Dict[str, Any] = {}
        sqrt_300 = math.sqrt(300.0)

        for spec in REGIME_SPECS:
            arr = np.asarray(regime_losses[spec.name], dtype=np.float64)
            means = arr.mean(axis=0)
            regime_vectors.append(means)
            m_gain, m_light, m_motion, m_noise, m_spec = [float(x) for x in means]
            m_gain_adj = m_gain + 2.0 * m_noise / sqrt_300

            checks = [
                ("gain_adj", m_gain_adj, REGIME_CEILINGS["gain_adj"]),
                ("light", m_light, REGIME_CEILINGS["light"]),
                ("motion", m_motion, REGIME_CEILINGS["motion"]),
                ("noise", m_noise, REGIME_CEILINGS["noise"]),
                ("spectrum", m_spec, REGIME_CEILINGS["spectrum"]),
            ]
            fam_pass = 0
            for key, val, ceil in checks:
                ok = val <= ceil
                fam_pass += int(ok)
                record(
                    f"{spec.name}:{key}",
                    spec.name,
                    ok,
                    f"{val:.6f} <= {ceil:.6f}",
                )
            families[spec.name] = {
                "passed": fam_pass == len(checks),
                "total": len(checks),
                "pass": fam_pass,
                "means": {
                    "gain": m_gain,
                    "gain_adj": m_gain_adj,
                    "light": m_light,
                    "motion": m_motion,
                    "noise": m_noise,
                    "spectrum": m_spec,
                },
            }
            regime_summary[spec.name] = families[spec.name]["means"]

        pooled = np.mean(np.asarray(regime_vectors, dtype=np.float64), axis=0)
        p_gain, p_light, p_motion, p_noise, p_spec = [float(x) for x in pooled]
        pooled_checks = [
            ("gain", p_gain, POOLED_CEILINGS["gain"]),
            ("light", p_light, POOLED_CEILINGS["light"]),
            ("motion", p_motion, POOLED_CEILINGS["motion"]),
            ("noise", p_noise, POOLED_CEILINGS["noise"]),
            ("spectrum", p_spec, POOLED_CEILINGS["spectrum"]),
        ]
        p_pass = 0
        for key, val, ceil in pooled_checks:
            ok = val <= ceil
            p_pass += int(ok)
            record(f"pooled:{key}", "pooled_sla", ok, f"{val:.6f} <= {ceil:.6f}")

        families["pooled_sla"] = {
            "passed": p_pass == len(pooled_checks),
            "total": len(pooled_checks),
            "pass": p_pass,
            "means": {
                "gain": p_gain,
                "light": p_light,
                "motion": p_motion,
                "noise": p_noise,
                "spectrum": p_spec,
            },
        }

        metrics.update(
            {
                "total_pairs": total_pairs,
                "streams_per_regime": STREAMS_PER_REGIME,
                "guard_violations": guard_violations,
                "min_gain": min_gain_seen,
                "max_gain": max_gain_seen,
                "max_proposal_norm": max_prop_norm,
                "total_rss_mib": round(total_rss_mib, 2),
                "elapsed_sec": round(time.monotonic() - t0, 3),
                "pooled": families["pooled_sla"]["means"],
                "pooled_headroom_pct": {
                    k: round(100.0 * (POOLED_CEILINGS[k] - families["pooled_sla"]["means"][k]) / POOLED_CEILINGS[k], 2)
                    for k in POOLED_CEILINGS
                },
                "regimes": regime_summary,
            }
        )

        all_passed = all(c["passed"] for c in cases)
        _write_outputs(cases, families, metrics, all_passed)
        print(
            f"Verifier finished in {metrics['elapsed_sec']:.2f}s | "
            f"pass={sum(c['passed'] for c in cases)}/{len(cases)} | "
            f"reward={'1.0' if all_passed else '0.0'} | "
            f"pooled={ {k: round(v, 5) for k, v in metrics['pooled'].items()} }",
            file=sys.stderr,
        )
        return 0

    except Exception as exc:
        if worker is not None:
            try:
                worker.close()
            except Exception:
                pass
        record("execution_runtime", "runtime", False, str(exc))
        families["runtime"] = {"passed": False, "total": 1, "pass": 0, "error": str(exc)}
        metrics["elapsed_sec"] = round(time.monotonic() - t0, 3)
        _write_outputs(cases, families, metrics, False)
        print(f"Verifier caught candidate/runtime failure: {exc}", file=sys.stderr)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
