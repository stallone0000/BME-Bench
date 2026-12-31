"""Blind independent verifier for contactless optical pulse sensor continual calibration."""

import hashlib
import json
import math
import os
import resource
import struct
import subprocess
import sys
import time
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from phantom import (
    N_FRAMES,
    N_PAIRS_PER_STREAM,
    N_STREAMS_PER_REGIME,
    POOLED_CEILINGS,
    REGIME_CEILINGS,
    generate_probe_streams,
    generate_suite,
    sd,
)

WORKSPACE = os.environ.get("BME_WORKSPACE", "/workspace")
LOG_DIR = os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier")
WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")

# Exact SHA-256 hashes of non-editable prefix & suffix (after universal newline conversion)
# computed directly from distributed environment/utils/util.py and environment/trainer.py.
EXPECTED_NON_EDITABLE = {
    "utils/util.py": {
        "prefix_sha256": "8f749e86d3c23a0c6edf999b2f6af0db20b830ab732d4f35787e608cd4bf26dd",
        "suffix_sha256": "6f1436e62990ae6c2e8ac2cd515f74131c083c082077276f24cf3e8ef955eb2b",
    },
    "trainer.py": {
        "prefix_sha256": "2579dc96e82f4c3321eeff02fce5ea3277b41b300e5ad4f0ebe7be7823036160",
        "suffix_sha256": "1babbc6157812d751f9f12bdde57294975beb853a96a7804c686deed6d2adc79",
    },
}

MAX_MEMORY_MIB = 3072.0  # 3 GiB total working memory budget


# ==============================================================================
# Immutable Evaluator Reference Engine (exact match to distributed source)
# ==============================================================================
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


def cal_psd_hr(output, Fs=30, return_type="psd"):
    sine, cosine = _basis(output.size(-1), Fs)
    output = output.float()
    complex_absolute = (output @ sine.T) ** 2 + (output @ cosine.T) ** 2
    complex_absolute = complex_absolute.clamp_min(1e-12)
    complex_absolute = complex_absolute / complex_absolute.sum(-1, keepdim=True)
    if return_type == "psd":
        return complex_absolute
    return complex_absolute.argmax(-1).float() + 40


def single_psd_hr(output, Fs=30, return_type="psd"):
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
    whole_max_val, whole_max_idx = complex_absolute.max(0)
    whole_max_idx = whole_max_idx.type(torch.float)
    if return_type == "psd":
        return complex_absolute
    return whole_max_idx + 40


class ImmutableRppgTrainer:
    def __init__(self):
        self.student = torch.zeros(10, 3)
        self.teacher = self.student.clone()

    def continue_tta(self, video, proposal):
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
        psds = cal_psd_hr(rppg)
        augment_rppgs = predict(self.teacher)[1:]
        augment_psds = cal_psd_hr(augment_rppgs)

        def confidence(views, reference):
            diff = F.normalize(views, dim=1) - F.normalize(reference, dim=0)
            return torch.exp(-torch.norm(diff, dim=1))

        confidence_scores = (
            confidence(augment_rppgs, rppg[0]) + confidence(augment_psds, psds[0])
        ) / 2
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


# ==============================================================================
# Source Integrity Verification
# ==============================================================================
def check_source_file(rel_path):
    full_path = os.path.join(WORKSPACE, rel_path)
    if not os.path.isfile(full_path):
        return False, f"Missing required file: {full_path}"
    try:
        raw = open(full_path, "rb").read().decode("utf-8")
    except Exception as exc:
        return False, f"Cannot read/decode {rel_path}: {exc}"
    norm = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = norm.split("\n")
    ib = [i for i, ln in enumerate(lines) if ln == "# BEGIN EDIT"]
    ie = [i for i, ln in enumerate(lines) if ln == "# END EDIT"]
    if len(ib) != 1 or len(ie) != 1:
        return False, f"{rel_path}: expected exactly one '# BEGIN EDIT' and '# END EDIT' marker (got {len(ib)}, {len(ie)})"
    if ib[0] >= ie[0]:
        return False, f"{rel_path}: '# BEGIN EDIT' must appear before '# END EDIT'"
    pref = "\n".join(lines[: ib[0] + 1])
    suff = "\n".join(lines[ie[0] :])
    pref_sha = hashlib.sha256(pref.encode("utf-8")).hexdigest()
    suff_sha = hashlib.sha256(suff.encode("utf-8")).hexdigest()
    exp = EXPECTED_NON_EDITABLE[rel_path]
    if pref_sha != exp["prefix_sha256"]:
        return False, f"{rel_path}: text before '# BEGIN EDIT' was modified"
    if suff_sha != exp["suffix_sha256"]:
        return False, f"{rel_path}: text after '# END EDIT' was modified"
    return True, "OK"


# ==============================================================================
# Subprocess Worker IPC Client
# ==============================================================================
class WorkerClient:
    def __init__(self):
        env = os.environ.copy()
        env["BME_WORKSPACE"] = WORKSPACE
        env.setdefault("OPENBLAS_NUM_THREADS", "2")
        env.setdefault("OMP_NUM_THREADS", "2")
        env.setdefault("MKL_NUM_THREADS", "2")
        env.setdefault("TORCH_NUM_THREADS", "2")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, WORKER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            env=env,
        )
        tag, payload = self._recv()
        if tag != 0 or payload != b"READY":
            msg = payload.decode("utf-8", errors="replace") if payload else "worker exited prematurely"
            self.close()
            raise RuntimeError(f"Worker init failed: {msg}")

    def _read_exact(self, n):
        chunks = []
        rem = n
        while rem > 0:
            b = self.proc.stdout.read(rem)
            if not b:
                return None
            chunks.append(b)
            rem -= len(b)
        return b"".join(chunks)

    def _send(self, cmd, payload=b""):
        self.proc.stdin.write(struct.pack("<BI", cmd, len(payload)))
        if payload:
            self.proc.stdin.write(payload)
        self.proc.stdin.flush()

    def _recv(self):
        hdr = self._read_exact(5)
        if hdr is None:
            return 2, b"WORKER_EOF"
        tag, length = struct.unpack("<BI", hdr)
        payload = self._read_exact(length) if length > 0 else b""
        if payload is None:
            return 2, b"WORKER_TRUNCATED"
        return tag, payload

    def reset_stream(self):
        self._send(1)
        tag, payload = self._recv()
        if tag != 0:
            raise RuntimeError(f"Worker reset failed: {payload.decode('utf-8', errors='replace')}")

    def step(self, video, student, teacher):
        buf = (
            np.ascontiguousarray(video, dtype=np.float64).tobytes()
            + np.ascontiguousarray(student, dtype=np.float64).tobytes()
            + np.ascontiguousarray(teacher, dtype=np.float64).tobytes()
        )
        self._send(2, buf)
        tag, payload = self._recv()
        if tag != 1:
            raise RuntimeError(payload.decode("utf-8", errors="replace"))
        return np.frombuffer(payload, dtype=np.float64).reshape(10, 3).copy()

    def peak_rss_mib(self):
        try:
            self._send(3)
            tag, payload = self._recv()
            if tag == 3 and len(payload) == 8:
                kb = struct.unpack("<Q", payload)[0]
                return kb / 1024.0
        except Exception:
            pass
        return 0.0

    def close(self):
        if self.proc is not None:
            try:
                self._send(0)
            except Exception:
                pass
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3.0)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
                except Exception:
                    pass
            self.proc = None


def parent_peak_rss_mib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_single_stream(worker, pairs):
    worker.reset_stream()
    trainer = ImmutableRppgTrainer()
    proposals = []
    pair_losses = []
    guard_failures = 0
    for pr in pairs:
        st_c = trainer.student.numpy().copy().astype(np.float64)
        te_c = trainer.teacher.numpy().copy().astype(np.float64)
        prop = worker.step(pr["X_cal"], st_c, te_c)
        proposals.append(prop)
        v_mat = trainer.continue_tta(pr["X_cal"], prop)
        if not np.all(np.isfinite(v_mat)):
            raise RuntimeError("NON_FINITE_COMMITTED_HEAD")
        v = v_mat.ravel()
        g = float(np.dot(pr["a"], v))
        if not math.isfinite(g) or g < 0.2 or g > 1.8:
            guard_failures += 1
        lv = pr["L_meas"] @ v
        mv = pr["M_meas"] @ v
        ev = pr["E_meas"] @ v
        y = pr["p_meas"] * g + lv + mv + ev
        sp_y = single_psd_hr(torch.tensor(y, dtype=torch.float32), Fs=30, return_type="psd").numpy()
        sp_p = single_psd_hr(torch.tensor(pr["p_meas"], dtype=torch.float32), Fs=30, return_type="psd").numpy()
        spec_dist = 0.5 * float(np.sum(np.abs(sp_y.astype(np.float64) - sp_p.astype(np.float64))))
        pair_losses.append(
            (
                abs(g - 1.0),
                sd(lv),
                sd(mv),
                sd(ev),
                spec_dist,
            )
        )
    return proposals, pair_losses, guard_failures


def write_outputs(cases, metrics, elapsed_sec):
    os.makedirs(LOG_DIR, exist_ok=True)
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    families = {}
    for c in cases:
        fam = c["family"]
        entry = families.setdefault(fam, {"total": 0, "pass": 0, "fail": 0})
        entry["total"] += 1
        if c["passed"]:
            entry["pass"] += 1
        else:
            entry["fail"] += 1

    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": round(elapsed_sec, 3),
        "families": families,
        "metrics": metrics,
        "cases": cases,
    }
    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")
    return reward


def main():
    t0 = time.time()
    torch.set_num_threads(1)

    cases = []
    metrics = {"regimes": {}, "pooled": {}, "memory_mib": {}}

    # ------------------------------------------------------------------
    # 1. Source Integrity Checks
    # ------------------------------------------------------------------
    src_ok = True
    for rel_path, cid in [
        ("utils/util.py", "source_integrity_util_py"),
        ("trainer.py", "source_integrity_trainer_py"),
    ]:
        ok, msg = check_source_file(rel_path)
        if not ok:
            src_ok = False
        cases.append(
            {
                "id": cid,
                "family": "source_integrity",
                "passed": ok,
                "detail": msg,
            }
        )

    # ------------------------------------------------------------------
    # 2. Spawn Isolated Worker & Run Determinism / Anti-Leakage Probe
    # ------------------------------------------------------------------
    worker = None
    worker_ok = False
    worker_err = ""
    try:
        worker = WorkerClient()
        worker_ok = True
    except Exception as exc:
        worker_err = str(exc)

    cases.append(
        {
            "id": "worker_startup_and_interface",
            "family": "anti_bypass_and_determinism",
            "passed": worker_ok,
            "detail": "OK" if worker_ok else worker_err[:400],
        }
    )

    if not worker_ok:
        # Mark remaining checks as failed cleanly without crashing
        cases.append(
            {
                "id": "determinism_and_stream_isolation",
                "family": "anti_bypass_and_determinism",
                "passed": False,
                "detail": "Skipped: worker failed to start",
            }
        )
        cases.append(
            {
                "id": "memory_budget",
                "family": "resource_budget",
                "passed": False,
                "detail": "Skipped: worker failed to start",
            }
        )
        for r_idx in range(12):
            cases.append(
                {
                    "id": f"regime_{r_idx+1:02d}",
                    "family": "hidden_regimes",
                    "passed": False,
                    "detail": "Skipped: worker failed to start",
                }
            )
        for k in ("gain", "light", "motion", "noise", "spectrum"):
            cases.append(
                {
                    "id": f"pooled_{k}",
                    "family": "pooled_sla",
                    "passed": False,
                    "detail": "Skipped: worker failed to start",
                }
            )
        write_outputs(cases, metrics, time.time() - t0)
        return 0

    try:
        # Determinism & zero cross-stream state leakage: Stream A -> Stream B -> Stream A
        probe_a, probe_b = generate_probe_streams()
        det_ok = False
        det_msg = ""
        try:
            props_a1, _, _ = run_single_stream(worker, probe_a)
            _props_b, _, _ = run_single_stream(worker, probe_b)
            props_a2, _, _ = run_single_stream(worker, probe_a)
            max_diff = max(float(np.max(np.abs(p1 - p2))) for p1, p2 in zip(props_a1, props_a2))
            det_ok = math.isfinite(max_diff) and max_diff <= 1e-12
            det_msg = f"max_abs_diff={max_diff:.3e}"
        except Exception as exc:
            det_ok = False
            det_msg = f"Probe error: {str(exc)[:300]}"

        cases.append(
            {
                "id": "determinism_and_stream_isolation",
                "family": "anti_bypass_and_determinism",
                "passed": det_ok,
                "detail": det_msg,
            }
        )

        # ------------------------------------------------------------------
        # 3. Full 12-Regime Hidden Suite (12 x 24 x 12 = 3,456 pairs)
        # ------------------------------------------------------------------
        suite = generate_suite(n_streams=N_STREAMS_PER_REGIME)
        regime_vectors = []
        aborted = False
        abort_reason = ""

        for spec, streams in suite:
            rid = spec["id"]
            fam = spec["family"]
            if aborted:
                cases.append(
                    {
                        "id": rid,
                        "family": fam,
                        "passed": False,
                        "detail": f"Aborted earlier: {abort_reason}",
                    }
                )
                continue

            all_losses = []
            guard_fails = 0
            reg_err = ""
            try:
                for pairs in streams:
                    _, pl, gf = run_single_stream(worker, pairs)
                    all_losses.extend(pl)
                    guard_fails += gf
            except Exception as exc:
                reg_err = str(exc)[:300]
                aborted = True
                abort_reason = f"{rid}: {reg_err}"

            if reg_err:
                cases.append(
                    {
                        "id": rid,
                        "family": fam,
                        "passed": False,
                        "detail": f"Execution error: {reg_err}",
                    }
                )
                continue

            arr = np.asarray(all_losses, dtype=np.float64)
            if arr.shape != (N_STREAMS_PER_REGIME*N_PAIRS_PER_STREAM, 5) or not np.isfinite(arr).all():
                cases.append({"id": rid, "family": fam, "passed": False,
                              "detail": "Missing or non-finite loss"})
                continue
            m_gain = float(np.mean(arr[:, 0]))
            m_light = float(np.mean(arr[:, 1]))
            m_motion = float(np.mean(arr[:, 2]))
            m_noise = float(np.mean(arr[:, 3]))
            m_spec = float(np.mean(arr[:, 4]))
            m_gain_adj = m_gain + 2.0 * m_noise / math.sqrt(float(N_FRAMES))
            regime_vectors.append([m_gain, m_light, m_motion, m_noise, m_spec])

            fails = []
            if guard_fails > 0:
                fails.append(f"gain_guard_violations={guard_fails}")
            if m_gain_adj > REGIME_CEILINGS["gain_adj"]:
                fails.append(f"gain_adj={m_gain_adj:.6f}>{REGIME_CEILINGS['gain_adj']}")
            if m_light > REGIME_CEILINGS["light"]:
                fails.append(f"light={m_light:.6f}>{REGIME_CEILINGS['light']}")
            if m_motion > REGIME_CEILINGS["motion"]:
                fails.append(f"motion={m_motion:.6f}>{REGIME_CEILINGS['motion']}")
            if m_noise > REGIME_CEILINGS["noise"]:
                fails.append(f"noise={m_noise:.6f}>{REGIME_CEILINGS['noise']}")
            if m_spec > REGIME_CEILINGS["spectrum"]:
                fails.append(f"spectrum={m_spec:.6f}>{REGIME_CEILINGS['spectrum']}")

            metrics["regimes"][rid] = {
                "gain": m_gain,
                "gain_adj": m_gain_adj,
                "light": m_light,
                "motion": m_motion,
                "noise": m_noise,
                "spectrum": m_spec,
                "guard_failures": guard_fails,
                "n_pairs": len(all_losses),
            }
            cases.append(
                {
                    "id": rid,
                    "family": fam,
                    "passed": len(fails) == 0,
                    "detail": "OK" if not fails else "; ".join(fails),
                }
            )

        # ------------------------------------------------------------------
        # 4. Pooled Ceilings (Arithmetic Mean Across the 12 Regime Means)
        # ------------------------------------------------------------------
        if len(regime_vectors) == 12:
            pooled_arr = np.mean(np.asarray(regime_vectors, dtype=np.float64), axis=0)
            pooled_map = {
                "gain": float(pooled_arr[0]),
                "light": float(pooled_arr[1]),
                "motion": float(pooled_arr[2]),
                "noise": float(pooled_arr[3]),
                "spectrum": float(pooled_arr[4]),
            }
            metrics["pooled"] = pooled_map
            for key in ("gain", "light", "motion", "noise", "spectrum"):
                val = pooled_map[key]
                ceil = POOLED_CEILINGS[key]
                ok = math.isfinite(val) and (val <= ceil)
                cases.append(
                    {
                        "id": f"pooled_{key}",
                        "family": "pooled_sla",
                        "passed": ok,
                        "detail": f"{val:.6f} <= {ceil}" if ok else f"{val:.6f} > {ceil}",
                    }
                )
        else:
            for key in ("gain", "light", "motion", "noise", "spectrum"):
                cases.append(
                    {
                        "id": f"pooled_{key}",
                        "family": "pooled_sla",
                        "passed": False,
                        "detail": f"Incomplete suite ({len(regime_vectors)}/12 regimes evaluated)",
                    }
                )

        # ------------------------------------------------------------------
        # 5. Memory Budget Check (<= 3 GiB total working memory)
        # ------------------------------------------------------------------
        w_rss = worker.peak_rss_mib()
        p_rss = parent_peak_rss_mib()
        tot_rss = w_rss + p_rss
        metrics["memory_mib"] = {
            "worker_peak_mib": round(w_rss, 2),
            "parent_peak_mib": round(p_rss, 2),
            "total_peak_mib": round(tot_rss, 2),
            "limit_mib": MAX_MEMORY_MIB,
        }
        mem_ok = tot_rss <= MAX_MEMORY_MIB
        cases.append(
            {
                "id": "memory_budget",
                "family": "resource_budget",
                "passed": mem_ok,
                "detail": f"total={tot_rss:.1f} MiB (worker={w_rss:.1f}, parent={p_rss:.1f}) <= {MAX_MEMORY_MIB:.0f} MiB",
            }
        )
    finally:
        worker.close()

    elapsed = time.time() - t0
    reward = write_outputs(cases, metrics, elapsed)
    print(
        f"Verification finished in {elapsed:.2f}s: "
        f"pass={sum(1 for c in cases if c['passed'])}/{len(cases)} reward={reward:.1f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
