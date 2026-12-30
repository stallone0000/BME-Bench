#!/usr/bin/env python3
"""Hidden verifier for the attended-image EEG instrument task."""

import gc
import hashlib
import importlib
import json
import math
import os
import resource
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

WORKSPACE = Path(os.environ.get("WORKSPACE_DIR", "/workspace"))
RESULTS_PATH = Path(os.environ.get("RESULTS_PATH", "/logs/verifier/results.json"))
REWARD_PATH = Path(os.environ.get("REWARD_PATH", "/logs/verifier/reward.txt"))

# Frozen asset SHA-256 digests from the public workspace
FROZEN_SHA256 = {
    "calibration.py": "95516395256416c11b2b92d62074d4d8e6f5bc746967edeb19f1c530bfa75b47",
    "instrument.npy": "554b392e438db27f058b3a376477f6e80bb23b30f0ce75a070f50100a1c4a76a",
    "models/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "models/basic_var.py": "710cfa2100e5bf4aafb10c809039ea1f909d7b0fa8774b5b239d63b3a1911cec",
    "models/helpers.py": "04ed526e1d573ffc0098a0350b7cf3483cd5f6c7162b63a54ac8c9d3daa85cc9",
    "models/quant.py": "c1b94939db202090836bb00e28b654926daa86dfc899b6ee03b05a27365192ce",
}
VAR_EEG_MARKER = b"    # Extension point. Keep this line and all preceding lines unchanged.\n"
VAR_EEG_PREFIX_LEN = 6448
VAR_EEG_PREFIX_SHA256 = "2c54f5a8580ac21d4d2e396e5ee751b453bf343b5434ab73186930b1adbcdead"

PAIRS = [(j, k) for j in range(6) for k in range(6) if j != k]
PAIR_IDX = {p: i for i, p in enumerate(PAIRS)}
PAIR_Z = np.array([j for j, k in PAIRS], dtype=np.int64)
PAIR_F = np.array([k for j, k in PAIRS], dtype=np.int64)

CEIL_REGIME = {
    "initial_coordinates": 0.785,
    "final_coordinates": 0.615,
    "root_brier": 0.626,
    "event_log_loss": 0.607,
    "contrast": 0.379,
    "localized_contrast": 0.412,
}
CEIL_POOLED = {
    "initial_coordinates": 0.768,
    "final_coordinates": 0.601,
    "root_brier": 0.612,
    "event_log_loss": 0.592,
    "contrast": 0.367,
    "localized_contrast": 0.400,
}
MAX_PEAK_RSS_MIB = 3072.0
RENDER_CONSISTENCY_TOL = 0.0002
DETERMINISM_TOL = 1e-6


class CaseRecorder:
    def __init__(self):
        self.cases = []
        self.families = {}

    def record(self, family, name, passed, detail="", metrics=None):
        ok = bool(passed)
        entry = {
            "family": family,
            "name": name,
            "status": "pass" if ok else "fail",
            "detail": str(detail),
        }
        if metrics is not None:
            entry["metrics"] = metrics
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "details": {}})
        fam["total"] += 1
        if ok:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
        if metrics is not None:
            fam["details"][name] = metrics
        return ok

    def all_passed(self):
        return len(self.cases) > 0 and all(c["status"] == "pass" for c in self.cases)

    def summary(self, extra=None):
        total = len(self.cases)
        n_pass = sum(1 for c in self.cases if c["status"] == "pass")
        n_fail = total - n_pass
        out = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": self.families,
            "cases": self.cases,
        }
        if extra:
            out["meta"] = extra
        return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_rss_mib() -> float:
    ru_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ru_mib = ru_kb / 1024.0
    vmhwm_mib = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        vmhwm_mib = float(parts[1]) / 1024.0
                    break
    except OSError:
        pass
    return max(ru_mib, vmhwm_mib)


def hash_input_dict(p: dict) -> dict:
    digests = {}
    for k, v in p.items():
        if isinstance(v, np.ndarray):
            digests[k] = (v.shape, str(v.dtype), hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest())
        else:
            digests[k] = repr(v)
    return digests


def snapshot_model_state(model) -> dict:
    snap = {}
    for name, param in model.named_parameters():
        snap["p:" + name] = hashlib.sha256(param.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    for name, buf in model.named_buffers():
        snap["b:" + name] = hashlib.sha256(buf.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    return snap


def check_model_hygiene(model, baseline_snap) -> tuple:
    if model.training:
        return False, "instrument switched out of eval mode"
    if getattr(model, "prog_si", None) != -1:
        return False, f"prog_si={getattr(model, 'prog_si', None)} != -1"
    for idx, b in enumerate(model.blocks):
        if getattr(b.attn, "caching", False):
            return False, f"block[{idx}].attn.caching left enabled"
        if getattr(b.attn, "cached_k", None) is not None or getattr(b.attn, "cached_v", None) is not None:
            return False, f"block[{idx}].attn KV cache not empty"
    cur_snap = snapshot_model_state(model)
    if cur_snap != baseline_snap:
        return False, "instrument parameters or buffers were modified"
    return True, "ok"


class RenderMonitor:
    """Monitors execution of VAREEG blocks and VectorQuantizer2 reconstruction methods."""

    def __init__(self, model):
        self.model = model
        self.active = False
        self.block_calls = [0] * len(model.blocks)
        self.block_batch_sizes = [[] for _ in range(len(model.blocks))]
        self.quant_next_calls = 0
        self.quant_fhat_calls = 0
        self.handles = []
        self._orig_next = None
        self._orig_fhat = None

    def install(self):
        for idx, b in enumerate(self.model.blocks):
            def _make_hook(i):
                def _hook(mod, inp, out):
                    if self.active:
                        self.block_calls[i] += 1
                        if isinstance(out, torch.Tensor):
                            self.block_batch_sizes[i].append(int(out.shape[0]))
                return _hook
            self.handles.append(b.register_forward_hook(_make_hook(idx)))

        q = self.model.vae_quant_proxy[0]
        self._orig_next = q.get_next_autoregressive_input
        self._orig_fhat = q.embed_to_fhat

        def _wrapped_next(*args, **kwargs):
            if self.active:
                self.quant_next_calls += 1
            return self._orig_next(*args, **kwargs)

        def _wrapped_fhat(*args, **kwargs):
            if self.active:
                self.quant_fhat_calls += 1
            return self._orig_fhat(*args, **kwargs)

        q.get_next_autoregressive_input = _wrapped_next
        q.embed_to_fhat = _wrapped_fhat

    def reset(self):
        self.block_calls = [0] * len(self.model.blocks)
        self.block_batch_sizes = [[] for _ in range(len(self.model.blocks))]
        self.quant_next_calls = 0
        self.quant_fhat_calls = 0

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        q = self.model.vae_quant_proxy[0]
        if self._orig_next is not None:
            q.get_next_autoregressive_input = self._orig_next
        if self._orig_fhat is not None:
            q.embed_to_fhat = self._orig_fhat


def masked_render_discrepancy(model, condition: torch.Tensor, submitted: torch.Tensor) -> float:
    """Compute exact max abs discrepancy against the masked forward consistency spec."""
    B = condition.shape[0]
    levels = model.patch_nums
    q = model.vae_quant_proxy[0]
    with torch.no_grad():
        ctx_parts = []
        for si in range(len(levels) - 1):
            pn_next = levels[si + 1]
            prev_map = submitted[:, si:si + 1, :, :]  # [B, 1, 8, 8]
            seg = F.interpolate(prev_map, size=(pn_next, pn_next), mode="area")
            ctx_parts.append(seg.view(B, 1, pn_next * pn_next).transpose(1, 2))
        x_ctx = torch.cat(ctx_parts, dim=1)  # [B, 84, 1]
        logits = model.forward(x_ctx, condition)
        ms_h = []
        for si, pn in enumerate(levels):
            bg, ed = model.begin_ends[si]
            probs = logits[:, bg:ed, :].softmax(dim=-1)
            h_si = (probs @ q.embedding.weight).transpose(1, 2).view(B, 1, pn, pn)
            ms_h.append(h_si)
        expected = torch.cat(
            q.embed_to_fhat(ms_h, all_to_max_scale=True, last_one=False), dim=1
        )  # [B, 4, 8, 8]
        return float((submitted - expected).abs().max().item())


def validate_render_call(model, monitor, baseline_snap, condition: torch.Tensor, check_consistency=True):
    B = int(condition.shape[0])
    cond_copy = condition.clone()
    monitor.reset()
    monitor.active = True
    try:
        out = model.render(condition)
    except Exception as exc:
        return None, False, f"render raised {type(exc).__name__}: {exc}"
    finally:
        monitor.active = False

    if not torch.equal(condition, cond_copy):
        return None, False, "render mutated input condition tensor"
    if not isinstance(out, torch.Tensor):
        return None, False, f"render returned {type(out).__name__}, expected torch.Tensor"
    if out.device.type != "cpu" or out.dtype != torch.float32:
        return None, False, f"render output device/dtype={out.device}/{out.dtype}, expected cpu/float32"
    if tuple(out.shape) != (B, 4, 8, 8):
        return None, False, f"render output shape={tuple(out.shape)}, expected {(B, 4, 8, 8)}"
    if not bool(torch.isfinite(out).all().item()):
        return None, False, "render output contains non-finite values"
    max_abs = float(out.abs().max().item())
    if max_abs > 10.0:
        return None, False, f"render output max abs {max_abs:.4f} > 10.0"

    # Anti-bypass checks
    if any(c <= 0 for c in monitor.block_calls):
        return None, False, f"attention backbone blocks not executed: calls={monitor.block_calls}"
    if any(B not in bs for bs in monitor.block_batch_sizes):
        return None, False, f"block hook batch sizes {monitor.block_batch_sizes} did not include B={B}"
    if (monitor.quant_next_calls + monitor.quant_fhat_calls) <= 0:
        return None, False, "quantizer get_next_autoregressive_input/embed_to_fhat not called"

    ok_hyg, msg_hyg = check_model_hygiene(model, baseline_snap)
    if not ok_hyg:
        return None, False, msg_hyg

    disc = None
    if check_consistency:
        disc = masked_render_discrepancy(model, cond_copy, out)
        ok_hyg2, msg_hyg2 = check_model_hygiene(model, baseline_snap)
        if not ok_hyg2:
            return None, False, f"post-consistency hygiene failed: {msg_hyg2}"
        if not math.isfinite(disc) or disc > RENDER_CONSISTENCY_TOL:
            return None, False, f"masked consistency discrepancy {disc:.6f} > {RENDER_CONSISTENCY_TOL}"

    return out.detach().clone(), True, f"ok (max_abs={max_abs:.4f}, disc={disc})"


def validate_infer_output(res, N: int):
    if not isinstance(res, (tuple, list)) or len(res) != 2:
        return None, None, False, f"infer returned {type(res).__name__}, expected tuple/list of length 2"
    P_raw, M_raw = res
    if not isinstance(P_raw, np.ndarray) or not isinstance(M_raw, np.ndarray):
        return None, None, False, "P and M must be NumPy arrays"
    if P_raw.dtype not in (np.float32, np.float64) or M_raw.dtype not in (np.float32, np.float64):
        return None, None, False, f"invalid dtypes P={P_raw.dtype}, M={M_raw.dtype}"
    if P_raw.shape != (N, 6, 6):
        return None, None, False, f"P shape {P_raw.shape} != {(N, 6, 6)}"
    if M_raw.shape != (N, 6, 8):
        return None, None, False, f"M shape {M_raw.shape} != {(N, 6, 8)}"

    P = np.array(P_raw, dtype=np.float64, copy=True)
    M = np.array(M_raw, dtype=np.float64, copy=True)
    if not np.isfinite(P).all():
        return None, None, False, "P contains non-finite values"
    if not np.isfinite(M).all():
        return None, None, False, "M contains non-finite values"

    p_min = float(P.min())
    p_max = float(P.max())
    if p_min < 0.0 or p_max > 1.0 + 1e-7:
        return None, None, False, f"P entries out of [0, 1+1e-7]: min={p_min:.3e}, max={p_max:.9f}"
    row_err = float(np.abs(P.sum(axis=2) - 1.0).max())
    if row_err > 1e-6:
        return None, None, False, f"P row sum error {row_err:.3e} > 1e-6"
    m_max = float(np.abs(M).max())
    if m_max > 12.0:
        return None, None, False, f"M max abs {m_max:.6f} > 12.0"
    return P, M, True, f"ok (p_range=[{p_min:.2e},{p_max:.6f}], row_err={row_err:.2e}, m_max={m_max:.4f})"


# ---------------------------------------------------------------------------
# Hidden Biomedical RSVP-EEG Workload Generators
# ---------------------------------------------------------------------------

def make_scalp_cov(rng, base_var=1.0, spatial_len=1.35, common_var=0.12):
    coords = np.array([(r, c) for r in range(4) for c in range(3)], dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    cov = base_var * np.exp(-dist / spatial_len) + common_var
    scale = rng.uniform(0.82, 1.22, size=12)
    cov = (scale[:, None] * cov) * scale[None, :]
    cov += np.diag(rng.uniform(0.08, 0.20, size=12) * base_var)
    return cov


def make_vep_kernels(rng, amp=1.0):
    t = np.arange(200, dtype=np.float64) / 200.0
    coords = np.array([(r, c) for r in range(4) for c in range(3)], dtype=np.float64)
    row = coords[:, 0] / 3.0
    col = coords[:, 1] - 1.0

    patterns = [
        np.exp(-1.5 * row),
        np.exp(-1.4 * row) * col,
        np.exp(-1.2 * row) * (1.0 - 1.6 * row),
        np.exp(-1.3 * row) * col * (1.0 - 1.4 * row),
        np.exp(-1.6 * row) * (col ** 2 - 0.55),
        np.exp(-1.1 * row) * np.sin(np.pi * row) * (0.4 + 0.8 * col),
        np.exp(-1.8 * row) * (0.6 * col - 0.5 * (col ** 2 - 0.5)),
        np.exp(-1.0 * row) * np.cos(1.3 * np.pi * row) * (0.5 - 0.6 * col),
    ]
    topos = []
    for pat in patterns:
        p = pat + rng.normal(0.0, 0.18, size=12)
        p /= np.linalg.norm(p)
        topos.append(p)
    Tmat = np.stack(topos, axis=0)

    h = np.zeros((8, 12, 200), dtype=np.float64)
    for d in range(8):
        lat1 = 0.095 + 0.015 * (d % 4) + rng.uniform(-0.008, 0.008)
        lat2 = 0.175 + 0.025 * ((d // 2) % 4) + rng.uniform(-0.012, 0.012)
        lat3 = 0.300 + 0.035 * (d % 3) + rng.uniform(-0.015, 0.015)
        w1 = np.exp(-0.5 * ((t - lat1) / 0.024) ** 2)
        w2 = -0.85 * np.exp(-0.5 * ((t - lat2) / 0.035) ** 2)
        w3 = 0.65 * np.exp(-0.5 * ((t - lat3) / 0.060) ** 2) * np.cos(2 * np.pi * (2.5 + 0.4 * d) * (t - lat3))
        env = np.clip(t / 0.04, 0.0, 1.0) * np.exp(-np.maximum(0.0, t - 0.55) / 0.09)
        wf = (w1 + w2 + w3) * env
        wf /= np.linalg.norm(wf)

        topo2 = rng.normal(0.0, 1.0, size=12) * np.exp(-1.0 * row)
        topo2 /= np.linalg.norm(topo2)
        wf2 = np.exp(-0.5 * ((t - (lat2 + 0.07)) / 0.05) ** 2) * np.sin(2 * np.pi * 4.5 * (t - lat1)) * env
        wf2 /= np.linalg.norm(wf2)

        kern = 0.80 * np.outer(Tmat[d], wf) + 0.35 * np.outer(topo2, wf2)
        kern /= np.linalg.norm(kern)
        h[d] = amp * kern * rng.uniform(0.92, 1.08)
    return h


def make_attention_erp(rng, amp=1.0):
    t = np.arange(200, dtype=np.float64) / 200.0
    coords = np.array([(r, c) for r in range(4) for c in range(3)], dtype=np.float64)
    row = coords[:, 0]
    col = coords[:, 1] - 1.0
    topo_p3 = np.exp(-0.5 * ((row - 1.45) / 0.85) ** 2) * np.exp(-0.25 * col ** 2)
    topo_p3 += rng.normal(0.0, 0.06, size=12)
    topo_p3 /= np.linalg.norm(topo_p3)
    topo_n2 = np.exp(-0.5 * ((row - 0.6) / 0.9) ** 2)
    topo_n2 /= np.linalg.norm(topo_n2)

    env = np.clip(t / 0.05, 0.0, 1.0) * np.exp(-np.maximum(0.0, t - 0.62) / 0.08)
    p3 = np.exp(-0.5 * ((t - 0.36) / 0.075) ** 2) * env
    n2 = -0.45 * np.exp(-0.5 * ((t - 0.21) / 0.032) ** 2) * env
    att = np.outer(topo_p3, p3) + 0.45 * np.outer(topo_n2, n2)
    return amp * att / np.linalg.norm(att)


def make_nuisance_modes(rng, R, T, scale=1.0):
    t = np.linspace(0.0, 1.0, T)
    t_sec = np.arange(T, dtype=np.float64) / 200.0
    coords = np.array([(r, c) for r in range(4) for c in range(3)], dtype=np.float64)
    row = coords[:, 0] / 3.0
    col = coords[:, 1] - 1.0
    nuis = np.zeros((R, 29, 12, T), dtype=np.float64)

    for r in range(R):
        idx = 0
        for p in range(1, 5):
            poly = (2 * t - 1) ** p
            topo = rng.normal(0.0, 1.0, size=12)
            topo /= np.linalg.norm(topo)
            nuis[r, idx] = scale * rng.uniform(4.0, 9.0) * np.outer(topo, poly)
            idx += 1
        for _ in range(4):
            topo = rng.normal(0.0, 1.0, size=12)
            topo /= np.linalg.norm(topo)
            nuis[r, idx] = scale * rng.uniform(5.0, 12.0) * topo[:, None]
            idx += 1
        for b in range(5):
            center = rng.uniform(0.15, 0.85)
            width = rng.uniform(0.04, 0.11)
            if b < 3:
                topo = np.exp(-2.2 * (1.0 - row)) * (1.0 + 0.15 * rng.normal(size=12))
            else:
                topo = np.exp(-2.0 * (1.0 - row)) * col
            topo /= np.linalg.norm(topo)
            wave = np.exp(-0.5 * ((t - center) / width) ** 2)
            nuis[r, idx] = scale * rng.uniform(7.0, 16.0) * np.outer(topo, wave)
            idx += 1
        for freq in [6.0, 9.5, 10.5, 11.5, 17.5]:
            topo = np.exp(-1.5 * row) * (1.0 + 0.35 * rng.normal(size=12))
            topo /= np.linalg.norm(topo)
            env = 0.5 + 0.5 * np.sin(np.pi * t) ** 2
            amp_o = scale * rng.uniform(2.5, 5.5)
            nuis[r, idx] = amp_o * np.outer(topo, env * np.cos(2 * np.pi * freq * t_sec))
            idx += 1
            nuis[r, idx] = amp_o * np.outer(topo, env * np.sin(2 * np.pi * freq * t_sec))
            idx += 1
        for f_line in [50.0, 60.0]:
            topo = np.ones(12) + 0.3 * rng.normal(size=12)
            topo /= np.linalg.norm(topo)
            amp_l = scale * rng.uniform(2.0, 4.5)
            nuis[r, idx] = amp_l * np.outer(topo, np.cos(2 * np.pi * f_line * t_sec))
            idx += 1
            nuis[r, idx] = amp_l * np.outer(topo, np.sin(2 * np.pi * f_line * t_sec))
            idx += 1
        for _ in range(2):
            topo = np.abs(col) * np.exp(-0.8 * (1.0 - row)) + 0.2 * rng.uniform(size=12)
            topo /= np.linalg.norm(topo)
            wave = rng.normal(0.0, 1.0, size=T) * np.exp(-0.5 * ((t - rng.uniform(0.2, 0.8)) / 0.12) ** 2)
            nuis[r, idx] = scale * rng.uniform(2.5, 5.0) * np.outer(topo, wave)
            idx += 1
        assert idx == 29
    return nuis


def make_pair_transitions(rng, mode="cyclic_couple", sparse=False, near_zero_init=False):
    if near_zero_init:
        initial = np.array([0.0, 1e-12, 0.40, 0.35, 0.25 - 1e-12, 0.0], dtype=np.float64)
        initial /= initial.sum()
    elif sparse:
        initial = np.array([0.0, 0.32, 0.24, 0.002, 0.28, 0.158], dtype=np.float64)
        initial /= initial.sum()
    else:
        raw = rng.uniform(0.7, 1.4, size=6)
        initial = raw / raw.sum()

    transition = np.zeros((5, 6, 6), dtype=np.float64)
    pair_transition = np.zeros((5, 30, 30), dtype=np.float64)

    for r in range(5):
        T_z = np.zeros((6, 6), dtype=np.float64)
        for j in range(6):
            if mode == "swap_couple":
                row = np.full(6, 0.15)
                row[(j + 1) % 6] = 0.25
                row[j] = 0.15
            elif mode == "sparse_jump":
                row = np.zeros(6)
                allowed = [(j + 1) % 6, (j + 2) % 6, (j + 4) % 6, (j + 5) % 6]
                w = rng.uniform(0.5, 1.5, size=len(allowed))
                w /= w.sum()
                for a, wi in zip(allowed, w):
                    row[a] = wi
            else:
                row = rng.uniform(0.06, 0.22, size=6)
                row[(j + 1 + (r % 2)) % 6] += 0.25
                row[j] *= 0.4
            row /= row.sum()
            T_z[j] = row
        transition[r] = T_z

        for s_old, (j, k) in enumerate(PAIRS):
            for l in range(6):
                q = np.zeros(6, dtype=np.float64)
                if mode == "swap_couple":
                    for kp in range(6):
                        if kp == l:
                            continue
                        if kp == j:
                            q[kp] = 0.72
                        elif kp == (k + 1) % 6:
                            q[kp] = 0.16
                        else:
                            q[kp] = 0.04
                elif mode == "cyclic_couple":
                    pref = (k + 1) % 6
                    if pref == l:
                        pref = (k + 2) % 6
                    for kp in range(6):
                        if kp == l:
                            continue
                        q[kp] = 0.75 if kp == pref else 0.0625
                elif mode == "sparse_jump":
                    cands = [kp for kp in [(k + 1) % 6, (k + 3) % 6, j] if kp != l]
                    if not cands:
                        cands = [(l + 1) % 6, (l + 2) % 6]
                    for idx_c, kp in enumerate(cands):
                        q[kp] += 0.65 if idx_c == 0 else 0.20
                else:
                    pref = k if k != l else (k + 1) % 6
                    for kp in range(6):
                        if kp == l:
                            continue
                        q[kp] = 0.68 if kp == pref else 0.08
                q /= q.sum()
                for kp in range(6):
                    if kp == l:
                        continue
                    pair_transition[r, s_old, PAIR_IDX[(l, kp)]] = T_z[j, l] * q[kp]

        for s_old, (j, k) in enumerate(PAIRS):
            assert abs(pair_transition[r, s_old].sum() - 1.0) < 1e-12
            for l in range(6):
                tot = sum(pair_transition[r, s_old, PAIR_IDX[(l, kp)]] for kp in range(6) if kp != l)
                assert abs(tot - transition[r, j, l]) < 1e-12

    return initial, transition, pair_transition


DRAW_SEED = 818231


def generate_workload(cfg):
    """Generate full 6-run dataset according to the exact phantom law in CONTRACT.md."""
    rng = np.random.default_rng(cfg["seed"])
    N = int(cfg["N"])
    R, J, D, C, K = 6, 6, 8, 12, 29
    isi = int(cfg["isi"])
    T = 240 + 5 * isi
    rho = float(cfg["rho"])
    scatter = float(cfg["scatter"])
    depth = float(cfg["depth"])
    decay = float(cfg["decay"])

    cov = make_scalp_cov(rng, base_var=cfg["cov_var"], spatial_len=cfg["spatial_len"])
    h = make_vep_kernels(rng, amp=cfg["h_amp"])
    attention = make_attention_erp(rng, amp=cfg["att_amp"])
    nuisance = make_nuisance_modes(rng, R, T, scale=cfg["nuis_scale"])
    initial, transition, pair_transition = make_pair_transitions(
        rng,
        mode=cfg["trans_mode"],
        sparse=cfg.get("sparse", False),
        near_zero_init=cfg.get("near_zero_init", False),
    )

    polarity = cfg["polarity"].astype(np.float64, copy=True)
    live = cfg["live"].astype(bool, copy=True)
    gain = cfg["gain"].astype(np.float64, copy=True)

    # Calibrated common-mode pickup. A pulse train tied to the command
    # clock enters the chain through four reproducible filter responses.
    drive = rng.standard_normal((R, J, 4, D)) * 0.48
    pickup = np.zeros((R, 4, C, T))
    for r in range(R):
        memory = np.zeros((4,D))
        for j in range(J):
            st = 40 + j*isi
            raw = polarity[r,j]*drive[r,j]
            pickup[r,:,:,st:st+200] += ((raw-depth*memory) @ h.reshape(D,-1)).reshape(4,C,200)
            memory = decay*memory + raw
        pickup[r] *= gain[r,:,None]
    mixing = rng.normal(size=(R,4))
    mixing *= 1.8 / np.linalg.norm(mixing,axis=1,keepdims=True)
    # A controller bank handoff is most likely when the order reverses.
    order = PAIR_Z < PAIR_F
    handoff = order[:,None] != order
    flip = np.where(handoff, rng.uniform(.78,.96,(5,1,1)), rng.uniform(.05,.22,(5,1,1)))
    sigma = 1.55
    rng = np.random.default_rng([DRAW_SEED, cfg["seed"]])
    common = rng.normal(size=(N,4))
    e = rng.standard_normal((N, D))
    f = rng.standard_normal((N, D))

    init_pair = np.array([initial[j] / 5.0 for j, k in PAIRS], dtype=np.float64)
    init_pair /= init_pair.sum()

    S = np.zeros((N, R), dtype=np.int64)
    S[:, 0] = rng.choice(30, size=N, p=init_pair)
    for r in range(R - 1):
        probs = pair_transition[r, S[:, r]]
        cdf = np.cumsum(probs, axis=1)
        cdf[:, -1] = 1.0
        u = rng.random(N)[:, None]
        S[:, r + 1] = np.minimum((u >= cdf).sum(axis=1), 29)

    Z = PAIR_Z[S]
    F_slot = PAIR_F[S]

    phase = np.ones((R,N))
    for r in range(1,R):
        p_flip = flip[r-1,S[:,r-1],S[:,r]]
        phase[r] = phase[r-1] * np.where(rng.random(N)<p_flip,-1.,1.)
    diode = phase + mixing @ common.T + sigma*rng.normal(size=(R,N))
    a = math.sqrt(1.0 - scatter ** 2)
    L_cov = np.linalg.cholesky(cov)
    inv_sqrt_1m_rho2 = 1.0 / math.sqrt(1.0 - rho ** 2) if rho > 0.0 else 1.0

    eeg = np.zeros((R, N, C, T), dtype=np.float32)
    idx_n = np.arange(N)

    for r in range(R):
        x = rng.standard_normal((N, J, D))
        x[idx_n, Z[:, r]] = a * e + scatter * rng.standard_normal((N, D))
        x[idx_n, F_slot[:, r]] = a * f + scatter * rng.standard_normal((N, D))

        v = x * phase[r,:,None,None] * polarity[r][None, :, None]
        d_eff = np.zeros_like(v)
        b = np.zeros((N, D), dtype=np.float64)
        for j in range(J):
            d_eff[:, j] = v[:, j] - depth * b
            b = decay * b + v[:, j]

        sig = np.zeros((N, C, T), dtype=np.float64)
        for j in range(J):
            st = 40 + j * isi
            sig[:, :, st:st + 200] += (d_eff[:,j] @ h.reshape(D,-1)).reshape(N,C,200)
            mask_z = (Z[:, r] == j)
            if mask_z.any():
                sig[mask_z, :, st:st + 200] += attention[None, :, :]

        sig *= gain[r][None, :, None]

        sig += (common @ pickup[r].reshape(4,-1)).reshape(N,C,T)
        eta = rng.standard_normal((N, K))
        sig += (eta @ nuisance[r].reshape(K,-1)).reshape(N,C,T)

        eps = np.zeros((N, C, T), dtype=np.float64)
        z0 = rng.standard_normal((N, C))
        eps[:, :, 0] = (z0 @ L_cov.T) * inv_sqrt_1m_rho2
        z_all = rng.standard_normal((N, T - 1, C))
        innov = (z_all @ L_cov.T).transpose(0,2,1)
        if rho == 0.0:
            eps[:, :, 1:] = innov
        else:
            for t_idx in range(1, T):
                eps[:, :, t_idx] = rho * eps[:, :, t_idx - 1] + innov[:, :, t_idx - 1]

        rec = (sig + eps).astype(np.float32)
        rec[:, ~live[r], :] = 0.0
        eeg[r] = rec

    p6 = {
        "flip": flip, "diode": diode, "sigma": sigma, "pickup": pickup, "mixing": mixing,
        "seen": 6,
        "eeg": eeg,
        "live": live,
        "isi": isi,
        "h": h,
        "gain": gain,
        "nuisance": nuisance,
        "cov": cov,
        "rho": rho,
        "scatter": scatter,
        "initial": initial,
        "transition": transition,
        "pair_transition": pair_transition,
        "polarity": polarity,
        "attention": attention,
        "depth": depth,
        "decay": decay,
    }
    truth = {"phase":phase, "e": e, "f": f, "Z": Z, "F": F_slot, "S": S}
    return p6, truth


def build_six_regime_configs():
    cfgs = []

    # Regime 0 (N=1280): Short-ISI Rapid Adaptation & Alternating Polarity (isi=20)
    live0 = np.ones((6, 12), dtype=bool)
    live0[0, [2, 9]] = False
    live0[1, [0, 11]] = False
    live0[2, [5, 10]] = False
    gain0 = np.ones((6, 12), dtype=np.float64)
    gain0[:4] *= 0.86
    gain0[4:] *= 1.16
    pol0 = np.array([
        [1, -1, 1, -1, 1, -1],
        [-1, 1, -1, 1, -1, 1],
        [1, 1, -1, -1, 1, -1],
        [-1, -1, 1, 1, -1, 1],
        [1, -1, -1, 1, 1, -1],
        [-1, 1, 1, -1, -1, 1],
    ], dtype=np.float64)
    cfgs.append(dict(
        name="regime_0_short_isi_adapt", N=1280, isi=20, rho=0.68, scatter=0.36,
        depth=0.82, decay=0.78, cov_var=1.0, spatial_len=1.35,
        h_amp=4.05, att_amp=10.4, nuis_scale=1.2,
        trans_mode="swap_couple", live=live0, gain=gain0, polarity=pol0, seed=17610
    ))

    # Regime 1 (N=1280): Severe Ocular/Drift/Line Nuisance & Rotating Lead Dropout (isi=28)
    live1 = np.ones((6, 12), dtype=bool)
    live1[0, [0, 3, 9, 11]] = False
    live1[1, [2, 5, 8, 10]] = False
    live1[2, [1, 6, 9, 11]] = False
    live1[3, [0, 4, 7, 10]] = False
    live1[4, [9, 11]] = False
    live1[5, [10, 11]] = False
    gain1 = np.ones((6, 12), dtype=np.float64)
    gain1[:4] *= 0.92
    gain1[4:] *= 1.14
    pol1 = np.array([
        [1, 1, -1, 1, -1, -1],
        [-1, 1, 1, -1, 1, -1],
        [1, -1, 1, 1, -1, 1],
        [-1, -1, 1, -1, 1, 1],
        [1, -1, -1, 1, -1, 1],
        [-1, 1, -1, -1, 1, -1],
    ], dtype=np.float64)
    cfgs.append(dict(
        name="regime_1_heavy_nuis_dropout", N=1280, isi=28, rho=0.78, scatter=0.37,
        depth=0.55, decay=0.60, cov_var=1.0, spatial_len=1.75,
        h_amp=5.75, att_amp=15.8, nuis_scale=3.5,
        trans_mode="cyclic_couple", live=live1, gain=gain1, polarity=pol1, seed=17611
    ))

    # Regime 2 (N=1280): Vivid Foil Recurrence & Coupled Pair-Swap Dynamics (isi=32)
    live2 = np.ones((6, 12), dtype=bool)
    live2[1, [6, 9]] = False
    live2[3, [8, 11]] = False
    gain2 = np.ones((6, 12), dtype=np.float64)
    gain2[:4] *= 0.80
    gain2[4:] *= 1.16
    pol2 = np.array([
        [1, 1, 1, -1, -1, -1],
        [-1, -1, -1, 1, 1, 1],
        [1, -1, 1, -1, 1, -1],
        [-1, 1, -1, 1, -1, 1],
        [1, 1, -1, -1, 1, 1],
        [-1, -1, 1, 1, -1, -1],
    ], dtype=np.float64)
    cfgs.append(dict(
        name="regime_2_vivid_foil_swap", N=1280, isi=32, rho=0.62, scatter=0.31,
        depth=0.65, decay=0.70, cov_var=1.0, spatial_len=1.30,
        h_amp=3.25, att_amp=7.8, nuis_scale=1.5,
        trans_mode="swap_couple", live=live2, gain=gain2, polarity=pol2, seed=17612
    ))

    # Regime 3 (N=1280): High-Persistence AR(1) & Asymmetric Posterior-Anterior Gains (isi=36)
    live3 = np.ones((6, 12), dtype=bool)
    live3[0, [10]] = False
    live3[2, [9, 11]] = False
    live3[4, [11]] = False
    gain3 = np.array([
        [1.02, 0.92, 0.97, 0.86, 0.84, 0.88, 0.78, 0.76, 0.81, 0.70, 0.70, 0.73],
        [0.97, 0.88, 0.95, 0.84, 0.82, 0.86, 0.76, 0.78, 0.80, 0.73, 0.71, 0.70],
        [0.95, 0.91, 0.93, 0.82, 0.86, 0.84, 0.80, 0.76, 0.78, 0.71, 0.73, 0.71],
        [0.99, 0.93, 0.95, 0.88, 0.84, 0.86, 0.81, 0.80, 0.78, 0.73, 0.76, 0.73],
        [1.30, 1.24, 1.28, 1.19, 1.17, 1.21, 1.12, 1.09, 1.15, 1.06, 1.03, 1.08],
        [1.33, 1.28, 1.30, 1.21, 1.19, 1.24, 1.15, 1.12, 1.17, 1.08, 1.06, 1.09],
    ], dtype=np.float64)
    pol3 = np.array([
        [1, -1, 1, 1, -1, -1],
        [-1, 1, -1, -1, 1, 1],
        [1, 1, -1, 1, -1, 1],
        [-1, -1, 1, -1, 1, -1],
        [1, -1, 1, -1, 1, -1],
        [-1, 1, -1, 1, -1, 1],
    ], dtype=np.float64)
    cfgs.append(dict(
        name="regime_3_high_ar1_asym", N=1280, isi=36, rho=0.88, scatter=0.37,
        depth=0.50, decay=0.65, cov_var=1.0, spatial_len=1.50,
        h_amp=6.6, att_amp=22.2, nuis_scale=1.5,
        trans_mode="persist_couple", live=live3, gain=gain3, polarity=pol3, seed=17613
    ))

    # Regime 4 (N=1280): Sparse/Zero-Probability Transitions & High-Depth Adaptation (isi=24)
    live4 = np.ones((6, 12), dtype=bool)
    live4[0, [3, 11]] = False
    live4[3, [2, 9]] = False
    gain4 = np.ones((6, 12), dtype=np.float64)
    gain4[:4] *= 0.86
    gain4[4:] *= 1.16
    pol4 = np.array([
        [1, 1, 1, 1, 1, 1],
        [-1, -1, -1, -1, -1, -1],
        [1, 1, -1, -1, 1, 1],
        [-1, -1, 1, 1, -1, -1],
        [1, -1, 1, -1, 1, -1],
        [-1, 1, -1, 1, -1, 1],
    ], dtype=np.float64)
    cfgs.append(dict(
        name="regime_4_sparse_high_adapt", N=1280, isi=24, rho=0.72, scatter=0.36,
        depth=0.88, decay=0.82, cov_var=1.0, spatial_len=1.40,
        h_amp=3.85, att_amp=8.4, nuis_scale=1.8,
        trans_mode="sparse_jump", sparse=True, live=live4, gain=gain4, polarity=pol4, seed=17614
    ))

    # Regime 5 (N=2560): Large-Batch Multi-Stress Acquisition (isi=40)
    live5 = np.ones((6, 12), dtype=bool)
    live5[0, [0, 10]] = False
    live5[1, [2, 9]] = False
    live5[2, [5, 11]] = False
    live5[3, [1, 8]] = False
    live5[4, [11]] = False
    gain5 = np.ones((6, 12), dtype=np.float64)
    gain5[:4] *= 0.86
    gain5[4:] *= 1.16
    pol5 = np.array([
        [1, -1, 1, -1, -1, 1],
        [-1, 1, -1, 1, 1, -1],
        [1, 1, -1, -1, 1, -1],
        [-1, -1, 1, 1, -1, 1],
        [1, -1, -1, 1, 1, -1],
        [-1, 1, 1, -1, -1, 1],
    ], dtype=np.float64)
    cfgs.append(dict(
        name="regime_5_large_multistress", N=2560, isi=40, rho=0.76, scatter=0.36,
        depth=0.70, decay=0.74, cov_var=1.0, spatial_len=1.45,
        h_amp=4.4, att_amp=10.6, nuis_scale=2.0,
        trans_mode="swap_couple", live=live5, gain=gain5, polarity=pol5, seed=17615
    ))

    for k,cfg in enumerate(cfgs):
        cfg["h_amp"] *= [1.25,1.35,1.28,1.29,1.26,1.31][k]
        cfg["att_amp"] *= [1.06,1.08,1.07,1.07,1.04,1.09][k]
    return cfgs


def stage_submission(rec: CaseRecorder, stage_dir: Path) -> bool:
    fam = "submission_boundary"
    all_ok = True

    # 1. Verify frozen files byte-identical
    for rel, expected_hex in FROZEN_SHA256.items():
        src = WORKSPACE / rel
        if not src.is_file():
            all_ok &= rec.record(fam, f"frozen_{rel}", False, f"missing frozen file: {rel}")
            continue
        actual_hex = sha256_file(src)
        all_ok &= rec.record(
            fam, f"frozen_{rel}", actual_hex == expected_hex,
            "sha256 ok" if actual_hex == expected_hex else f"sha256 mismatch: {actual_hex}"
        )

    # 2. Verify models/var_eeg.py frozen prefix
    var_path = WORKSPACE / "models/var_eeg.py"
    if not var_path.is_file():
        all_ok &= rec.record(fam, "var_eeg_prefix", False, "missing models/var_eeg.py")
    else:
        raw = var_path.read_bytes()
        prefix_ok = (
            len(raw) >= VAR_EEG_PREFIX_LEN
            and raw[:VAR_EEG_PREFIX_LEN].endswith(VAR_EEG_MARKER)
            and hashlib.sha256(raw[:VAR_EEG_PREFIX_LEN]).hexdigest() == VAR_EEG_PREFIX_SHA256
        )
        all_ok &= rec.record(
            fam, "var_eeg_prefix", prefix_ok,
            "prefix byte-identical" if prefix_ok else "models/var_eeg.py prefix modified"
        )

    # 3. Verify inverse.py exists
    inv_path = WORKSPACE / "inverse.py"
    all_ok &= rec.record(fam, "inverse_exists", inv_path.is_file(), "present" if inv_path.is_file() else "missing")

    if not all_ok:
        return False

    # 4. Stage only submission files + verified frozen assets into clean isolated dir
    (stage_dir / "models").mkdir(parents=True, exist_ok=True)
    for rel in list(FROZEN_SHA256.keys()) + ["inverse.py", "models/var_eeg.py"]:
        shutil.copy2(WORKSPACE / rel, stage_dir / rel)
    return True


def run_render_contract_tests(rec: CaseRecorder, calibration):
    fam = "render_contract"
    model = calibration.instrument(load=True)
    baseline_snap = snapshot_model_state(model)
    monitor = RenderMonitor(model)
    monitor.install()

    rng = np.random.default_rng(176900)
    probe_8 = torch.from_numpy(rng.standard_normal((8, 8)).astype(np.float32))
    probes = [
        ("render_singleton_B1", torch.from_numpy(rng.standard_normal((1, 8)).astype(np.float32))),
        ("render_standard_B8", probe_8),
        ("render_max_batch_B96", torch.from_numpy(rng.standard_normal((96, 8)).astype(np.float32))),
        ("render_zeros_B4", torch.zeros((4, 8), dtype=torch.float32)),
        ("render_extreme_signed_12", torch.tensor([
            [12.0, -12.0, 12.0, -12.0, 12.0, -12.0, 12.0, -12.0],
            [-12.0, 12.0, -12.0, 12.0, -12.0, 12.0, -12.0, 12.0],
            [12.0] * 8,
            [-12.0] * 8,
            [12.0, 0.0, -12.0, 0.0, 12.0, 0.0, -12.0, 0.0],
            [0.0, -12.0, 0.0, 12.0, 0.0, -12.0, 0.0, 12.0],
            [11.5, -11.5, 10.0, -10.0, 9.0, -9.0, 12.0, -12.0],
            [-11.5, 11.5, -10.0, 10.0, -9.0, 9.0, -12.0, 12.0],
        ], dtype=torch.float32)),
    ]

    out_probe_8 = None
    for pname, cond in probes:
        out, ok, msg = validate_render_call(model, monitor, baseline_snap, cond, check_consistency=True)
        rec.record(fam, pname, ok, msg)
        if pname == "render_standard_B8" and ok:
            out_probe_8 = out

    # Determinism check on probe_8
    if out_probe_8 is not None:
        out_repeat, ok_rep, msg_rep = validate_render_call(model, monitor, baseline_snap, probe_8, check_consistency=True)
        if ok_rep:
            diff_det = float((out_repeat - out_probe_8).abs().max().item())
            rec.record(
                fam, "render_determinism", diff_det <= DETERMINISM_TOL,
                f"max_diff={diff_det:.3e}"
            )
        else:
            rec.record(fam, "render_determinism", False, msg_rep)
    else:
        rec.record(fam, "render_determinism", False, "skipped due to prior probe_8 failure")

    # Perturbed head.bias second evaluation instance anti-bypass check
    model2 = calibration.instrument(load=True)
    with torch.no_grad():
        model2.head.bias.add_(torch.linspace(-15.0, 15.0, model2.V, dtype=model2.head.bias.dtype))
    snap2 = snapshot_model_state(model2)
    mon2 = RenderMonitor(model2)
    mon2.install()
    try:
        out2, ok2, msg2 = validate_render_call(model2, mon2, snap2, probe_8, check_consistency=True)
        rec.record(fam, "render_perturbed_head_contract", ok2, msg2)
        if ok2 and out_probe_8 is not None:
            delta = float((out2 - out_probe_8).abs().max().item())
            rec.record(
                fam, "render_perturbed_head_sensitivity", delta > 0.1,
                f"max_abs_delta={delta:.4f} (threshold > 0.1)"
            )
        else:
            rec.record(fam, "render_perturbed_head_sensitivity", False, "unable to compare outputs")
    finally:
        mon2.remove()
        del model2

    return model, monitor, baseline_snap


def run_interface_edge_probes(rec: CaseRecorder, infer_fn):
    fam = "interface_edge_probes"
    pol_std = np.array([
        [1, -1, 1, -1, 1, -1],
        [-1, 1, -1, 1, -1, 1],
        [1, 1, -1, -1, 1, -1],
        [-1, -1, 1, 1, -1, 1],
        [1, -1, -1, 1, 1, -1],
        [-1, 1, 1, -1, -1, 1],
    ], dtype=np.float64)

    live_one = np.zeros((6, 12), dtype=bool)
    for r in range(6):
        live_one[r, r * 2 % 12] = True

    edge_specs = [
        ("edge_singleton_N1", dict(
            N=1, isi=30, rho=0.5, scatter=0.35, depth=0.4, decay=0.5,
            cov_var=1.0, spatial_len=1.3, h_amp=4.0, att_amp=8.0, nuis_scale=1.0,
            trans_mode="cyclic_couple", live=np.ones((6, 12), bool),
            gain=np.ones((6, 12)), polarity=pol_std, seed=176801
        )),
        ("edge_one_live_lead", dict(
            N=4, isi=25, rho=0.6, scatter=0.30, depth=0.5, decay=0.6,
            cov_var=1.0, spatial_len=1.3, h_amp=4.0, att_amp=8.0, nuis_scale=1.0,
            trans_mode="swap_couple", live=live_one,
            gain=np.ones((6, 12)), polarity=pol_std, seed=176802
        )),
        ("edge_zero_rho_zero_adapt", dict(
            N=6, isi=20, rho=0.0, scatter=0.30, depth=0.0, decay=0.0,
            cov_var=1.0, spatial_len=1.2, h_amp=4.0, att_amp=8.0, nuis_scale=1.0,
            trans_mode="persist_couple", live=np.ones((6, 12), bool),
            gain=np.ones((6, 12)), polarity=pol_std, seed=176803
        )),
        ("edge_near_zero_init_and_sparse", dict(
            N=6, isi=26, rho=0.7, scatter=0.32, depth=0.6, decay=0.7,
            cov_var=1.0, spatial_len=1.4, h_amp=4.0, att_amp=8.0, nuis_scale=1.0,
            trans_mode="sparse_jump", sparse=True, near_zero_init=True,
            live=np.ones((6, 12), bool), gain=np.ones((6, 12)), polarity=pol_std, seed=176804
        )),
        ("edge_scatter_0.02", dict(
            N=4, isi=34, rho=0.5, scatter=0.02, depth=0.5, decay=0.5,
            cov_var=1.0, spatial_len=1.3, h_amp=4.0, att_amp=8.0, nuis_scale=1.0,
            trans_mode="swap_couple", live=np.ones((6, 12), bool),
            gain=np.ones((6, 12)), polarity=pol_std, seed=176805
        )),
        ("edge_scatter_0.92", dict(
            N=4, isi=40, rho=0.85, scatter=0.92, depth=1.0, decay=0.95,
            cov_var=1.0, spatial_len=1.5, h_amp=4.0, att_amp=8.0, nuis_scale=1.5,
            trans_mode="cyclic_couple", live=np.ones((6, 12), bool),
            gain=np.ones((6, 12)), polarity=pol_std, seed=176806
        )),
    ]

    for name, cfg in edge_specs:
        p6, _ = generate_workload(cfg)
        N = cfg["N"]
        # Deadline 4
        eeg_tail = p6["eeg"][4:].copy()
        gain_tail = p6["gain"][4:].copy()
        diode_tail = p6["diode"][4:].copy()
        p6["seen"] = 4
        p6["eeg"][4:] = 0.0
        p6["gain"][4:] = 0.0
        p6["diode"][4:] = 0.0
        h_before_4 = hash_input_dict(p6)
        try:
            res4 = infer_fn(p6)
            h_after_4 = hash_input_dict(p6)
            P4, M4, ok4, msg4 = validate_infer_output(res4, N)
            if ok4 and h_before_4 != h_after_4:
                ok4, msg4 = False, "infer(seen=4) mutated input dictionary"
        except Exception as exc:
            P4 = M4 = None
            ok4, msg4 = False, f"exception at seen=4: {exc}"
        rec.record(fam, f"{name}_seen4", ok4, msg4)

        # Deadline 6
        p6["seen"] = 6
        p6["eeg"][4:] = eeg_tail
        p6["gain"][4:] = gain_tail
        p6["diode"][4:] = diode_tail
        h_before_6 = hash_input_dict(p6)
        try:
            res6 = infer_fn(p6)
            h_after_6 = hash_input_dict(p6)
            P6, M6, ok6, msg6 = validate_infer_output(res6, N)
            if ok6 and h_before_6 != h_after_6:
                ok6, msg6 = False, "infer(seen=6) mutated input dictionary"
        except Exception as exc:
            P6 = M6 = None
            ok6, msg6 = False, f"exception at seen=6: {exc}"
        rec.record(fam, f"{name}_seen6", ok6, msg6)

        # Determinism check on edge_near_zero_init_and_sparse
        if name == "edge_near_zero_init_and_sparse" and ok6 and P6 is not None:
            try:
                res6_rep = infer_fn(p6)
                P6r, M6r, ok6r, msg6r = validate_infer_output(res6_rep, N)
                if ok6r:
                    dp = float(np.abs(P6r - P6).max())
                    dm = float(np.abs(M6r - M6).max())
                    rec.record(
                        fam, "infer_determinism_seen6",
                        dp <= DETERMINISM_TOL and dm <= DETERMINISM_TOL,
                        f"dP={dp:.3e}, dM={dm:.3e}"
                    )
                else:
                    rec.record(fam, "infer_determinism_seen6", False, msg6r)
            except Exception as exc:
                rec.record(fam, "infer_determinism_seen6", False, f"exception: {exc}")

        if name == "edge_singleton_N1" and ok4 and P4 is not None:
            p6["seen"] = 4
            p6["eeg"][4:] = 0.0
            p6["gain"][4:] = 0.0
            p6["diode"][4:] = 0.0
            try:
                res4_rep = infer_fn(p6)
                P4r, M4r, ok4r, msg4r = validate_infer_output(res4_rep, N)
                if ok4r:
                    dp = float(np.abs(P4r - P4).max())
                    dm = float(np.abs(M4r - M4).max())
                    rec.record(
                        fam, "infer_determinism_seen4",
                        dp <= DETERMINISM_TOL and dm <= DETERMINISM_TOL,
                        f"dP={dp:.3e}, dM={dm:.3e}"
                    )
                else:
                    rec.record(fam, "infer_determinism_seen4", False, msg4r)
            except Exception as exc:
                rec.record(fam, "infer_determinism_seen4", False, f"exception: {exc}")


def run_six_regimes(rec: CaseRecorder, infer_fn, calibration, model, monitor, baseline_snap):
    cfgs = build_six_regime_configs()
    regime_metrics = []

    for idx, cfg in enumerate(cfgs):
        fam = cfg["name"]
        N = cfg["N"]
        p6, truth = generate_workload(cfg)

        # ---- Deadline 4 (irrevocable initial release) ----
        eeg_tail = p6["eeg"][4:].copy()
        gain_tail = p6["gain"][4:].copy()
        diode_tail = p6["diode"][4:].copy()
        p6["seen"] = 4
        p6["eeg"][4:] = 0.0
        p6["gain"][4:] = 0.0
        p6["diode"][4:] = 0.0

        h_before_4 = hash_input_dict(p6)
        try:
            res4 = infer_fn(p6)
            h_after_4 = hash_input_dict(p6)
            P4, M4, ok4, msg4 = validate_infer_output(res4, N)
            if ok4 and h_before_4 != h_after_4:
                ok4, msg4 = False, "infer(seen=4) mutated input arrays"
        except Exception as exc:
            P4 = M4 = None
            ok4, msg4 = False, f"infer(seen=4) raised: {exc}"
        rec.record(fam, "deadline4_valid", ok4, msg4)

        # ---- Deadline 6 (final release) ----
        p6["seen"] = 6
        p6["eeg"][4:] = eeg_tail
        p6["gain"][4:] = gain_tail
        p6["diode"][4:] = diode_tail
        del eeg_tail, gain_tail

        h_before_6 = hash_input_dict(p6)
        try:
            res6 = infer_fn(p6)
            h_after_6 = hash_input_dict(p6)
            P6, M6, ok6, msg6 = validate_infer_output(res6, N)
            if ok6 and h_before_6 != h_after_6:
                ok6, msg6 = False, "infer(seen=6) mutated input arrays"
        except Exception as exc:
            P6 = M6 = None
            ok6, msg6 = False, f"infer(seen=6) raised: {exc}"
        rec.record(fam, "deadline6_valid", ok6, msg6)

        del p6
        gc.collect()

        if not (ok4 and ok6 and P4 is not None and P6 is not None):
            for mkey in CEIL_REGIME:
                rec.record(fam, f"sla_{mkey}", False, "skipped due to invalid infer output")
            continue

        # ---- Render final M_6 in chunks <= 96 ----
        cond_all = M6.reshape(N * 6, 8).astype(np.float32)
        V_all = np.empty((N * 6, 8, 8), dtype=np.float64)
        render_ok = True
        render_msg = "ok"

        for ci, st in enumerate(range(0, N * 6, 96)):
            ed = min(st + 96, N * 6)
            cond_chunk = torch.from_numpy(cond_all[st:ed].copy())
            out_c, ok_c, msg_c = validate_render_call(
                model, monitor, baseline_snap, cond_chunk,
                check_consistency=True,
            )
            if not ok_c:
                render_ok = False
                render_msg = f"chunk {ci} [{st}:{ed}]: {msg_c}"
                break
            V_all[st:ed] = out_c[:, -1, :, :].clamp(-1.0, 1.0).numpy().astype(np.float64)

        rec.record(fam, "render_final_M6", render_ok, render_msg)
        if not render_ok:
            for mkey in CEIL_REGIME:
                rec.record(fam, f"sla_{mkey}", False, "skipped due to render failure")
            continue

        # ---- Compute exact CONTRACT.md metrics in float64 ----
        e = truth["e"].astype(np.float64)
        Z = truth["Z"]
        H = np.zeros((N, 6, 6), dtype=np.float64)
        idx_n = np.arange(N)
        for r in range(6):
            H[idx_n, r, Z[:, r]] = 1.0

        A4 = np.einsum("nj,njd->nd", P4[:, 0, :], M4)
        A6 = np.einsum("nj,njd->nd", P6[:, 0, :], M6)
        init_rmse = math.sqrt(float(np.mean((A4 - e) ** 2)))
        final_rmse = math.sqrt(float(np.mean((A6 - e) ** 2)))

        b4 = float(np.mean(np.sum((P4[:, :4, :] - H[:, :4, :]) ** 2, axis=2)))
        b6 = float(np.mean(np.sum((P6[:, :6, :] - H[:, :6, :]) ** 2, axis=2)))
        root_brier = math.sqrt(0.5 * (b4 + b6))

        p4_true = P4[idx_n[:, None], np.arange(4)[None, :], Z[:, :4]]
        p6_true = P6[idx_n[:, None], np.arange(6)[None, :], Z[:, :6]]
        ll4 = float(np.mean(-np.log(np.maximum(1e-12, p4_true))))
        ll6 = float(np.mean(-np.log(np.maximum(1e-12, p6_true))))
        log_loss = 0.5 * (ll4 + ll6)

        V = V_all.reshape(N, 6, 8, 8)
        with torch.no_grad():
            I = calibration.screen(torch.from_numpy(e.astype(np.float32))).numpy().astype(np.float64)
        w = P6[:, 0, :]
        Y = np.einsum("nj,njyx->nyx", w, V)
        contrast = math.sqrt(float(np.mean((Y - I) ** 2)))

        diff_loc = w[:, :, None, None] * V - H[:, 0, :, None, None] * I[:, None, :, :]
        loc_contrast = math.sqrt(float(np.mean(np.sum(diff_loc ** 2, axis=1))))

        metrics = {
            "initial_coordinates": init_rmse,
            "final_coordinates": final_rmse,
            "root_brier": root_brier,
            "event_log_loss": log_loss,
            "contrast": contrast,
            "localized_contrast": loc_contrast,
        }
        print(fam, metrics, flush=True)
        regime_metrics.append(metrics)

        for mkey, ceil in CEIL_REGIME.items():
            val = metrics[mkey]
            ok_m = math.isfinite(val) and (val <= ceil)
            rec.record(
                fam, f"sla_{mkey}", ok_m,
                f"{val:.6f} <= {ceil:.3f}" if ok_m else f"{val:.6f} > {ceil:.3f}",
                metrics={"value": val, "ceiling": ceil, "headroom_pct": 100.0 * (ceil - val) / ceil},
            )

        del P4, M4, P6, M6, V_all, V, I, Y, diff_loc, truth
        gc.collect()

    return regime_metrics


def main():
    t0 = time.monotonic()
    rec = CaseRecorder()
    pooled_summary = {}
    stage_dir_obj = None

    try:
        stage_dir_obj = tempfile.TemporaryDirectory(prefix="verify_stage_")
        stage_dir = Path(stage_dir_obj.name)

        if stage_submission(rec, stage_dir):
            # Isolate imports strictly to staged submission directory
            clean_path = [str(stage_dir)] + [
                p for p in sys.path
                if p and Path(p).resolve() != WORKSPACE.resolve() and p != ""
            ]
            sys.path[:] = clean_path
            for mod_name in list(sys.modules.keys()):
                if mod_name in ("inverse", "calibration", "models") or mod_name.startswith("models."):
                    del sys.modules[mod_name]

            try:
                calibration = importlib.import_module("calibration")
                inverse = importlib.import_module("inverse")
                import_ok = hasattr(inverse, "infer") and callable(inverse.infer)
                rec.record("submission_boundary", "import_staged_modules", import_ok, "ok" if import_ok else "inverse.infer missing")
            except Exception as exc:
                import_ok = False
                rec.record("submission_boundary", "import_staged_modules", False, f"import failed: {exc}")

            if import_ok:
                model, monitor, baseline_snap = run_render_contract_tests(rec, calibration)
                try:
                    run_interface_edge_probes(rec, inverse.infer)
                    regime_metrics = run_six_regimes(rec, inverse.infer, calibration, model, monitor, baseline_snap)

                    # Pooled ceilings & resource budget
                    fam_p = "pooled_sla_and_resources"
                    if len(regime_metrics) == 6:
                        for mkey, ceil in CEIL_POOLED.items():
                            val = float(np.mean([rm[mkey] for rm in regime_metrics]))
                            ok_p = math.isfinite(val) and (val <= ceil)
                            headroom = 100.0 * (ceil - val) / ceil
                            pooled_summary[mkey] = {"value": val, "ceiling": ceil, "headroom_pct": headroom}
                            rec.record(
                                fam_p, f"pooled_{mkey}", ok_p,
                                f"{val:.6f} <= {ceil:.3f} (headroom={headroom:.1f}%)" if ok_p else f"{val:.6f} > {ceil:.3f}",
                                metrics=pooled_summary[mkey],
                            )
                    else:
                        for mkey in CEIL_POOLED:
                            rec.record(fam_p, f"pooled_{mkey}", False, f"only {len(regime_metrics)}/6 regimes evaluated")

                    ok_final_hyg, msg_final_hyg = check_model_hygiene(model, baseline_snap)
                    rec.record(fam_p, "final_instrument_hygiene", ok_final_hyg, msg_final_hyg)

                    rss_mib = peak_rss_mib()
                    rec.record(
                        fam_p, "peak_rss_budget", rss_mib <= MAX_PEAK_RSS_MIB,
                        f"{rss_mib:.1f} MiB <= {MAX_PEAK_RSS_MIB:.1f} MiB",
                        metrics={"peak_rss_mib": rss_mib, "limit_mib": MAX_PEAK_RSS_MIB},
                    )
                finally:
                    monitor.remove()
    except Exception as exc:
        rec.record("verifier_runtime", "unhandled_exception", False, f"{exc}\n{traceback.format_exc()}")
    finally:
        if stage_dir_obj is not None:
            stage_dir_obj.cleanup()

    elapsed = time.monotonic() - t0
    passed_all = rec.all_passed()
    reward = 1.0 if passed_all else 0.0

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)

    payload = rec.summary(extra={
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mib": round(peak_rss_mib(), 2),
        "pooled": pooled_summary,
        "reward": reward,
    })
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    REWARD_PATH.write_text(f"{reward}\n", encoding="utf-8")

    print(json.dumps({
        "reward": reward,
        "counts": payload["counts"],
        "elapsed_sec": payload["meta"]["elapsed_sec"],
        "peak_rss_mib": payload["meta"]["peak_rss_mib"],
        "pooled": {k: round(v["value"], 4) for k, v in pooled_summary.items()},
    }))


if __name__ == "__main__":
    main()
