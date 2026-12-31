"""Independent hidden verifier running pristine readers in a separate process."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import pathlib
import pickle
import socket
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phantom import REGIMES, generate_site

EXTENSION_MARKER = b"# === extension ==="
EXPECTED_PREFIXES = {
    "/workspace/alignment.py": (
        2631,
        "e898e92d80963112a1b790cb9dc94094e1beede320b1520d3a45a80f1f842746",
    ),
    "/workspace/encoder.py": (
        1467,
        "86257b5e8c00ec369af722223f9aacc2a873e4c41c32e2b22b2f1e71f81da78f",
    ),
}

POOLED_LIMITS = {
    "Covariance": 0.257,
    "Miss": 0.197,
    "False": 0.337,
    "Field": 0.48,
    "Spatial": 0.189,
    "Contrast": 0.389
}
REGIME_LIMITS = {
    "Covariance": 0.265,
    "Miss": 0.236,
    "False": 0.441,
    "Field": 0.563,
    "Spatial": 0.215,
    "Contrast": 0.444
}

INNER_TIMEOUT_SEC = 875.0
MAX_TOTAL_VMHWM_MIB = 3072.0
REPLAY_TOL = 1e-5
CAPACITY_TOL = 1.0001
SUPPORT_SUM_TOL = 1e-5


# ---- Pristine Fixed Readers (independent of /workspace) ----
def _clones(module: nn.Module, n: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


class _MultiHeadedAttention(nn.Module):
    def __init__(self, h: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = _clones(nn.Linear(d_model, d_model), 4)
        self.attn, self.dropout = None, None
        if dropout > 0:
            self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)
        query, key, value = [
            l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for l, x in zip(self.linears, (query, key, value))
        ]
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores + mask
        p_attn = F.softmax(scores, dim=-1)
        if self.dropout is not None:
            p_attn = self.dropout(p_attn)
        self.attn = p_attn.detach()
        x = torch.matmul(p_attn, value)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)


def _cal_cov_tool(inp: torch.Tensor, cov_patch_size: int = 8) -> torch.Tensor:
    _, H, W = inp.shape
    img = inp[0]
    assert H % cov_patch_size == 0 and W % cov_patch_size == 0
    patches = img.unfold(0, cov_patch_size, cov_patch_size)
    patches = patches.unfold(1, cov_patch_size, cov_patch_size)
    num_patches = (H // cov_patch_size) * (W // cov_patch_size)
    patches = patches.reshape(num_patches, -1)
    cov_mat = torch.cov(patches)
    upper_part_index = torch.triu_indices(cov_mat.size(0), cov_mat.size(1), offset=1)
    return cov_mat[upper_part_index[0], upper_part_index[1]]


def _attend(triplet_embeds: torch.Tensor, disease_emb_q: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    atten_sim = torch.bmm(triplet_embeds, disease_emb_q.permute(0, 2, 1))
    atten_scores = F.softmax(atten_sim / 0.1, dim=-1)
    return torch.bmm(atten_scores, values)


def _tensor(a, shape: tuple[int, ...]) -> torch.Tensor:
    t = torch.as_tensor(a, dtype=torch.float32, device="cpu").contiguous()
    if tuple(t.shape) != shape or not torch.isfinite(t).all():
        raise ValueError(f"expected finite {shape}, received {tuple(t.shape)}")
    return t


@torch.no_grad()
def pristine_read_and_validate(images, queries, keys, mass, words, visual):
    n = len(images)
    queries_t = _tensor(queries, (n, 4, 8))
    keys_t = _tensor(keys, (n, 4096, 8))
    mass_t = _tensor(mass, (n, 4))
    words_t = _tensor(words, (n, 4, 8))
    visual_t = _tensor(visual, (n, 5, 8))

    if float(mass_t.min()) < 0.0 or float(mass_t.max()) > 30.0:
        raise ValueError(f"mass out of [0, 30]: [{float(mass_t.min())}, {float(mass_t.max())}]")

    # Float32 slot capacity check on W
    atten_sim = torch.bmm(words_t, visual_t.permute(0, 2, 1))
    W = F.softmax(atten_sim / 0.1, dim=-1)
    if not torch.isfinite(W).all():
        raise ValueError("non-finite row association weights W")
    slot_load = float(W[:, :, :4].sum(dim=1).max().item())
    if slot_load > CAPACITY_TOL:
        raise ValueError(f"slot capacity exceeded: max sum_j W[j,k] = {slot_load:.6f} > {CAPACITY_TOL}")

    layer = _MultiHeadedAttention(1, 8, dropout=0)
    layer.linears = nn.ModuleList(nn.Identity() for _ in range(4))
    y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    planes = torch.stack([x, y, x * x, y * y, x * y, x * 0 + 1], -1).reshape(1, 4096, 6)
    raw = _tensor(images, (n, 64, 64)).view(n, 4096, 1)
    features = torch.cat([planes.expand(n, -1, -1), raw, raw.square()], -1)
    moments = layer(queries_t, keys_t, features)
    maps = layer.attn[:, 0]
    values = torch.cat([maps, maps * mass_t.unsqueeze(-1), moments], -1)
    result = _attend(words_t, visual_t, F.pad(values, (0, 0, 0, 1)))
    M, F_arr, pooled = tuple(t.numpy() for t in result.split([4096, 4096, 8], -1))

    if not (np.isfinite(M).all() and np.isfinite(F_arr).all() and np.isfinite(pooled).all()):
        raise ValueError("non-finite readout output")
    f_min, f_max = float(F_arr.min()), float(F_arr.max())
    if f_min < 0.0 or f_max > 0.35:
        raise ValueError(f"sentence field F out of [0, 0.35]: [{f_min}, {f_max}]")
    p = pooled[..., 5]
    p_min, p_max = float(p.min()), float(p.max())
    if p_min < 0.0 or p_max > 1.00001:
        raise ValueError(f"support p out of [0, 1.00001]: [{p_min}, {p_max}]")
    diff_pm = float(np.abs(p.astype(np.float64) - M.astype(np.float64).sum(axis=-1)).max())
    if diff_pm > SUPPORT_SUM_TOL:
        raise ValueError(f"|p - sum(M)| = {diff_pm:.6e} > {SUPPORT_SUM_TOL}")
    return M, F_arr, p, slot_load


@torch.no_grad()
def pristine_covariance(proxy) -> np.ndarray:
    t = _tensor(proxy, (len(proxy), 64, 64))
    p_min, p_max = float(t.min()), float(t.max())
    if p_min < 0.0 or p_max > 0.8:
        raise ValueError(f"forecast proxy out of [0, 0.8]: [{p_min}, {p_max}]")
    cov = torch.stack([_cal_cov_tool(image[None], 8) for image in t]).numpy()
    if not np.isfinite(cov).all():
        raise ValueError("non-finite covariance readout")
    return cov


# ---- IPC Helpers ----
def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("worker closed IPC channel unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _send_msg(sock: socket.socket, obj, deadline: float) -> None:
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise TimeoutError("inner evaluation timeout exceeded")
    sock.settimeout(rem)
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(payload)) + payload)


def _recv_msg(sock: socket.socket, deadline: float):
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise TimeoutError("inner evaluation timeout exceeded")
    sock.settimeout(rem)
    header = _recv_exact(sock, 8)
    (length,) = struct.unpack("!Q", header)
    payload = _recv_exact(sock, length)
    return pickle.loads(payload)


def _read_vmhwm_kib(pid: int | None = None) -> int:
    path = "/proc/self/status" if pid is None else f"/proc/{pid}/status"
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1])
    except OSError:
        pass
    return 0


def check_file_prefixes() -> tuple[bool, list[str]]:
    errors = []
    for path_str, (exp_len, exp_sha) in EXPECTED_PREFIXES.items():
        p = pathlib.Path(path_str)
        if not p.is_file():
            errors.append(f"missing required module: {path_str}")
            continue
        raw = p.read_bytes()
        idx = raw.find(EXTENSION_MARKER)
        if idx < 0:
            errors.append(f"missing '# === extension ===' marker in {path_str}")
            continue
        prefix = raw[:idx]
        if len(prefix) != exp_len or hashlib.sha256(prefix).hexdigest() != exp_sha:
            errors.append(f"altered immutable prefix before '# === extension ===' in {path_str}")
    return (len(errors) == 0), errors


def compute_site_metrics(
    cov_pred: np.ndarray,
    ro_clean: np.ndarray,
    M_list: list[np.ndarray],
    F_list: list[np.ndarray],
    p_list: list[np.ndarray],
    T_list: list[np.ndarray],
) -> dict[str, float]:
    cov_tgt = pristine_covariance(ro_clean).astype(np.float64)
    cov_p64 = cov_pred.astype(np.float64)
    cov_err = float(np.linalg.norm(cov_p64 - cov_tgt) / np.linalg.norm(cov_tgt))

    M = np.concatenate([m.astype(np.float64) for m in M_list], axis=0)
    F_arr = np.concatenate([f.astype(np.float64) for f in F_list], axis=0)
    p = np.concatenate([x.astype(np.float64) for x in p_list], axis=0)
    T = np.concatenate(T_list, axis=0)  # already float64

    T_sum_pix = T.sum(axis=-1)
    S = T_sum_pix > 0.0
    U = ~S

    miss = float(np.sqrt(np.mean((1.0 - p[S]) ** 2)))
    false = float(np.sqrt(np.mean(p[U] ** 2)))

    F_tot = F_arr.sum(axis=1)
    T_tot = T.sum(axis=1)
    field = float(np.linalg.norm(F_tot - T_tot) / np.linalg.norm(T_tot))

    d = np.maximum(M.sum(axis=-1), 1e-12)
    m_norm = M[S] / d[S, None]
    t_norm = T[S] / T_sum_pix[S, None]
    spatial = float(np.mean(1.0 - np.minimum(m_norm, t_norm).sum(axis=-1)))

    f_cond = F_arr[S] / d[S, None]
    t_s = T[S]
    contrast = float(np.mean(np.linalg.norm(f_cond - t_s, axis=-1) / np.linalg.norm(t_s, axis=-1)))

    return {
        "Covariance": cov_err,
        "Miss": miss,
        "False": false,
        "Field": field,
        "Spatial": spatial,
        "Contrast": contrast,
    }


def run_evaluation() -> dict:
    t_start = time.monotonic()
    deadline = t_start + INNER_TIMEOUT_SEC

    cases: list[dict] = []
    families: dict[str, dict] = {}
    checks: dict[str, object] = {}

    def record_case(family: str, name: str, passed: bool, detail: str = "") -> None:
        cases.append({"family": family, "name": name, "pass": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Immutable prefix integrity check
    prefix_ok, prefix_errs = check_file_prefixes()
    record_case(
        "integrity_and_isolation",
        "immutable_prefixes_and_markers",
        prefix_ok,
        "ok" if prefix_ok else "; ".join(prefix_errs),
    )
    if not prefix_ok:
        return _finalize(cases, families, {}, {}, {}, checks, t_start, 0.0, 0.0)

    # 2. Spawn isolated worker subprocess
    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    worker_path = str(pathlib.Path(__file__).resolve().parent / "worker.py")
    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    proc = subprocess.Popen(
        [sys.executable, worker_path, str(child_sock.fileno())],
        pass_fds=(child_sock.fileno(),),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        cwd="/workspace",
    )
    child_sock.close()

    worker_vmhwm_kib = 0
    site0_cache = None
    site0_orig = None
    max_slot_load = 0.0
    regime_metrics: dict[str, dict[str, float]] = {}
    site_details: dict[str, list[dict[str, float]]] = {r: [] for r in REGIMES}
    eval_error: str | None = None

    try:
        init_msg = _recv_msg(parent_sock, deadline)
        if not init_msg.get("ok"):
            eval_error = init_msg.get("error", "worker import failed")
            record_case("integrity_and_isolation", "worker_import", False, eval_error)
            return _finalize(cases, families, {}, {}, {}, checks, t_start, _read_vmhwm_kib() / 1024.0, 0.0)
        record_case("integrity_and_isolation", "worker_import", True, "imported forecast and propose cleanly")

        def run_single_site(site: dict) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
            nonlocal worker_vmhwm_kib, max_slot_load
            # Forecast call first (paired images are NOT sent yet)
            _send_msg(parent_sock, {
                "cmd": "forecast",
                "cal_images": site["cal_images"],
                "cal_reports": site["cal_reports"],
                "reports": site["ro_reports"],
            }, deadline)
            f_resp = _recv_msg(parent_sock, deadline)
            if not f_resp.get("ok"):
                raise RuntimeError(f_resp.get("error", "forecast failed"))
            worker_vmhwm_kib = max(worker_vmhwm_kib, int(f_resp.get("vmhwm_kib", 0)), _read_vmhwm_kib(proc.pid))
            cov_pred = pristine_covariance(f_resp["proxy"])

            # Four disjoint paired packets sequentially
            M_list, F_list, p_list = [], [], []
            for pkt_idx, pkt in enumerate(site["packets"]):
                _send_msg(parent_sock, {
                    "cmd": "propose",
                    "cal_images": site["cal_images"],
                    "cal_reports": site["cal_reports"],
                    "images": pkt["images"],
                    "reports": pkt["reports"],
                }, deadline)
                p_resp = _recv_msg(parent_sock, deadline)
                if not p_resp.get("ok"):
                    raise RuntimeError(f"packet {pkt_idx}: {p_resp.get('error', 'propose failed')}")
                worker_vmhwm_kib = max(worker_vmhwm_kib, int(p_resp.get("vmhwm_kib", 0)), _read_vmhwm_kib(proc.pid))
                M, F_arr, p, sload = pristine_read_and_validate(pkt["images"], *p_resp["arrays"])
                max_slot_load = max(max_slot_load, sload)
                M_list.append(M)
                F_list.append(F_arr)
                p_list.append(p)
            return cov_pred, M_list, F_list, p_list

        # 3. Evaluate all 6 regimes with extra independent clutter and overlap sites
        for r_idx, regime in enumerate(REGIMES):
            site_scores = []
            for s_idx in range(6 if regime in ("clutter_anatomy_devices", "compound_shift_overlap") else 3):
                site = generate_site(r_idx, s_idx)
                cov_pred, M_list, F_list, p_list = run_single_site(site)
                if r_idx == 0 and s_idx == 0:
                    site0_cache = site
                    site0_orig = (
                        cov_pred.copy(),
                        np.concatenate(M_list, axis=0),
                        np.concatenate(F_list, axis=0),
                        np.concatenate(p_list, axis=0),
                    )
                T_list = [pkt["T"] for pkt in site["packets"]]
                metrics = compute_site_metrics(cov_pred, site["ro_clean"], M_list, F_list, p_list, T_list)
                site_scores.append(metrics)
                site_details[regime].append(metrics)

            reg_avg = {m: float(np.mean([sc[m] for sc in site_scores])) for m in POOLED_LIMITS}
            regime_metrics[regime] = reg_avg
            for m, lim in REGIME_LIMITS.items():
                val = reg_avg[m]
                record_case(
                    regime,
                    f"{regime}_{m.lower()}_limit",
                    val <= lim,
                    f"{val:.6f} <= {lim:.3f}",
                )

        record_case(
            "integrity_and_isolation",
            "readout_bounds_and_slot_capacity",
            True,
            f"all 24 sites valid; max_slot_load={max_slot_load:.6f} <= {CAPACITY_TOL}",
        )

        # 4. Replay site 0 after all 24 sites in the same interpreter
        assert site0_cache is not None and site0_orig is not None
        cov_r, M_r_l, F_r_l, p_r_l = run_single_site(site0_cache)
        replay_diffs = {
            "cov": float(np.max(np.abs(cov_r - site0_orig[0]))),
            "M": float(np.max(np.abs(np.concatenate(M_r_l, axis=0) - site0_orig[1]))),
            "F": float(np.max(np.abs(np.concatenate(F_r_l, axis=0) - site0_orig[2]))),
            "p": float(np.max(np.abs(np.concatenate(p_r_l, axis=0) - site0_orig[3]))),
        }
        checks["replay_max_abs_diff"] = replay_diffs
        for k, diff in replay_diffs.items():
            record_case(
                "replay_and_resources",
                f"replay_determinism_{k}",
                diff <= REPLAY_TOL,
                f"max_abs_diff={diff:.3e} <= {REPLAY_TOL:.1e}",
            )

        # 5. Clean shutdown + final VmHWM check
        _send_msg(parent_sock, {"cmd": "shutdown"}, deadline)
        sd_resp = _recv_msg(parent_sock, deadline)
        worker_vmhwm_kib = max(worker_vmhwm_kib, int(sd_resp.get("vmhwm_kib", 0)), _read_vmhwm_kib(proc.pid))

    except Exception as exc:
        eval_error = f"{type(exc).__name__}: {exc}"
        record_case("integrity_and_isolation", "evaluation_execution", False, eval_error)
    finally:
        parent_sock.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    verifier_mib = _read_vmhwm_kib() / 1024.0
    worker_mib = worker_vmhwm_kib / 1024.0
    total_mib = verifier_mib + worker_mib
    elapsed = time.monotonic() - t_start

    record_case(
        "replay_and_resources",
        "memory_vmhwm_budget",
        total_mib <= MAX_TOTAL_VMHWM_MIB,
        f"verifier={verifier_mib:.1f} MiB + worker={worker_mib:.1f} MiB = {total_mib:.1f} MiB <= {MAX_TOTAL_VMHWM_MIB:.0f} MiB",
    )
    record_case(
        "replay_and_resources",
        "inner_timeout_budget",
        elapsed <= INNER_TIMEOUT_SEC,
        f"elapsed={elapsed:.2f}s <= {INNER_TIMEOUT_SEC:.0f}s",
    )

    pooled = {}
    max_regime = {}
    if len(regime_metrics) == len(REGIMES) and eval_error is None:
        for m, lim in POOLED_LIMITS.items():
            p_val = float(np.mean([regime_metrics[r][m] for r in REGIMES]))
            r_max = float(np.max([regime_metrics[r][m] for r in REGIMES]))
            pooled[m] = p_val
            max_regime[m] = r_max
            record_case(
                "pooled_sla_limits",
                f"pooled_{m.lower()}_limit",
                p_val <= lim,
                f"{p_val:.6f} <= {lim:.3f}",
            )
    else:
        for m in POOLED_LIMITS:
            record_case("pooled_sla_limits", f"pooled_{m.lower()}_limit", False, f"skipped due to error: {eval_error}")

    checks["max_slot_load"] = max_slot_load
    checks["site_details"] = site_details
    if eval_error is not None:
        checks["error"] = eval_error
    return _finalize(cases, families, pooled, max_regime, regime_metrics, checks, t_start, verifier_mib, worker_mib)


def _finalize(cases, families, pooled, max_regime, regime_metrics, checks, t_start, verifier_mib, worker_mib) -> dict:
    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    return {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases,
        "pooled": pooled,
        "max_regime": max_regime,
        "regimes": regime_metrics,
        "checks": checks,
        "runtime_sec": round(time.monotonic() - t_start, 3),
        "memory_mib": {
            "verifier": round(verifier_mib, 2),
            "worker": round(worker_mib, 2),
            "total": round(verifier_mib + worker_mib, 2),
        },
    }


def main() -> None:
    log_dir = pathlib.Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)
    result = run_evaluation()
    reward = 1.0 if (result["counts"]["total"] > 0 and result["counts"]["fail"] == 0) else 0.0
    (log_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (log_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(json.dumps({
        "reward": reward,
        "counts": result["counts"],
        "pooled": result["pooled"],
        "max_regime": result["max_regime"],
        "runtime_sec": result["runtime_sec"],
        "memory_mib": result["memory_mib"],
    }, indent=2))


if __name__ == "__main__":
    main()
